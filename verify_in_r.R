# Independent R implementation for selected UNIFI estimands. Requires base R only.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop("Usage: Rscript verify_in_r.R results/<run>/unifi_model_input.csv")
}
d <- read.csv(args[[1]], na.strings = c("nan", "NA"))
healing <- d[!is.na(d$y), ]
stopifnot(nrow(healing) == 542L, sum(healing$y) == 83L)

model <- glm(y ~ t * z, data = healing, family = binomial())
reduced <- update(model, . ~ t + z)
wald <- coef(summary(model))["t:z", ]
waldbounds <- exp(wald[1] + qnorm(c(.025, .975)) * wald[2])
lrt <- anova(reduced, model, test = "LRT")[["Pr(>Chi)"]][2]
cat("UNIFI week 8 healing:", nrow(healing), "participants,", sum(healing$y), "events\n")
cat("Main interaction OR, Wald CI, Wald P, LRT P:", exp(wald[1]), waldbounds, wald[4], lrt, "\n")

knots <- quantile(healing$z, c(.1, .5, .9))
basis <- splines::ns(healing$z, knots = knots[2], Boundary.knots = knots[c(1, 3)])
healing$s1 <- basis[, 1]
healing$s2 <- basis[, 2]
spline0 <- glm(y ~ t + s1 + s2, data = healing, family = binomial())
spline1 <- glm(y ~ t + s1 + s2 + t:z, data = healing, family = binomial())
spline2 <- glm(y ~ t * (s1 + s2), data = healing, family = binomial())
cat("Spline joint / nonlinear LRT P:", anova(spline0, spline2, test = "LRT")[["Pr(>Chi)"]][2],
    anova(spline1, spline2, test = "LRT")[["Pr(>Chi)"]][2], "\n")

h <- healing[complete.cases(healing[, c("lp", "ep")]), ]
unadjusted <- glm(y ~ t * z, data = h, family = binomial())
adjusted <- glm(y ~ t * z + t * (lp + ep), data = h, family = binomial())
remission <- glm(rem ~ t * z, data = d, family = binomial())
cat("Histology subset:", nrow(h), "participants,", sum(h$y), "events\n")
cat("Histology interaction OR, unadjusted / adjusted:", exp(coef(unadjusted)["t:z"]),
    exp(coef(adjusted)["t:z"]), "\n")
cat("Clinical remission interaction OR:", exp(coef(remission)["t:z"]), "\n")

# Fit Firth's penalty by optimizing the objective directly, independently of the Python score solver.
x <- model.matrix(model)
y <- model.response(model.frame(model))
objective <- function(b) {
  p <- plogis(drop(x %*% b))
  w <- p * (1 - p)
  logdet <- as.numeric(determinant(crossprod(x, w * x), logarithm = TRUE)$modulus)
  -(sum(dbinom(y, 1, p, log = TRUE)) + logdet / 2)
}
control <- list(reltol = 1e-13)
firth <- optim(coef(model), objective, method = "BFGS", control = control)
stopifnot(firth$convergence == 0L)
profile_lr <- function(value) {
  nuisance <- optim(firth$par[1:3], function(b) objective(c(b, value)),
                    method = "BFGS", control = control)
  stopifnot(nuisance$convergence == 0L)
  2 * (nuisance$value - firth$value)
}
limit <- function(value) profile_lr(value) - qchisq(.95, df = 1)
lo <- uniroot(limit, c(-2, firth$par[4]), tol = 1e-8)$root
hi <- uniroot(limit, c(firth$par[4], 2), tol = 1e-8)$root
cat("Firth OR, penalized profile CI, penalized LRT P:", exp(c(firth$par[4], lo, hi)),
    pchisq(profile_lr(0), df = 1, lower.tail = FALSE), "\n")

