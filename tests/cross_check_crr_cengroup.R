# tests/cross_check_crr_cengroup.R
#
# cmprsk::crr reference for stratified censoring (cengroup) with a cause of
# interest whose events fall after another stratum's last follow-up time, used
# by tests/test_fine_gray.py. crr sets a stratum's censoring survival to 0
# beyond its last observed time.
#
# Input:  tests/fixtures/crr_cengroup_data.csv (x1, x2, x3, time, status, cg)
# Output: tests/fixtures/crr_cengroup_ref.csv  (kind, index, value; kind is coef,
#         loglik, se (robust standard errors), time or cif)
#
# Usage: Rscript tests/cross_check_crr_cengroup.R   (cmprsk 2.2-12, R 4.5.x)

suppressPackageStartupMessages(library(cmprsk))
d <- read.csv("tests/fixtures/crr_cengroup_data.csv")
cov <- as.matrix(d[, c("x1", "x2", "x3")])
f <- crr(d$time, d$status, cov, failcode = 2, cencode = 0, cengroup = d$cg, gtol = 1e-10)
p <- predict(f, cov1 = cov[1:5, , drop = FALSE])
out <- rbind(
    data.frame(kind = "coef", index = seq_along(f$coef) - 1, value = unname(f$coef)),
    data.frame(kind = "loglik", index = 0, value = f$loglik),
    data.frame(kind = "se", index = seq_along(f$coef) - 1, value = sqrt(diag(f$var))),
    data.frame(kind = "time", index = seq_len(nrow(p)) - 1, value = p[, 1]),
    data.frame(kind = "cif", index = seq_along(p[, -1]) - 1, value = as.vector(t(p[, -1])))
)
write.csv(out, "tests/fixtures/crr_cengroup_ref.csv", row.names = FALSE)
print(f$coef, digits = 15)
