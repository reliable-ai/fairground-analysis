# Load packages
library(tidyverse)
library(patchwork)
library(ggiraph)
library(ranger)

set.seed(80539)

# Load all scripts in the R directory, which do *not* start with a `_`
lapply(
  list.files(path = "R/", pattern = "^[^_].*\\.R$", full.names = TRUE),
  source
)
