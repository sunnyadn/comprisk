suppressPackageStartupMessages(library(randomForestSRC))
stopifnot(as.character(packageVersion("randomForestSRC")) == "3.6.2")
args <- commandArgs(trailingOnly=TRUE)
seed <- as.integer(args[[1]])
options(rf.cores=as.integer(Sys.getenv("SLURM_CPUS_PER_TASK")))
df <- read.csv("cohort.csv")
train <- scan("train.txt", what=integer(),quiet=TRUE)+1L
test <- scan("test.txt", what=integer(),quiet=TRUE)+1L
tr <- df[train,]; te <- df[test,]
rm(df); invisible(gc())
fit <- rfsrc(Surv(time,status)~.,data=tr,ntree=100,
             mtry=ceiling(sqrt(ncol(tr)-2L)),nodesize=3,nsplit=10,
             samptype="swor",importance="none",seed= -seed)
pred <- predict(fit,newdata=te,importance="none")
stopifnot(nrow(pred$predicted)==length(test))
options(digits=17)
out <- sprintf("rf-%d.csv",seed)
write.csv(data.frame(idx=test-1L,risk=pred$predicted[,1]),paste0(out,".tmp"),row.names=FALSE)
stopifnot(file.rename(paste0(out,".tmp"),out))
writeLines(as.character(1-tail(pred$err.rate[,"event.1"],1)),sprintf("native-%d.txt",seed))
