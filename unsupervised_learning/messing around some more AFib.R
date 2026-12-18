library(tidyverse)

# Read the ECG data
folder <- "C:/Users/azhai/Downloads/564 Machine Learning"

ecg <- read_csv(
  file.path(folder, "labeled_data.csv"),
  show_col_types = FALSE
)

print(dim(ecg))  # Expected: 1000 x 4000

# Convert ECG measurements to a numeric matrix
x <- as.matrix(ecg)
storage.mode(x) <- "double"

print(sum(is.na(x)))  # Ideally, this is 0

# Keep the known groups separate from the measurements
truth <- factor(
  c(rep("AFIB", 500), rep("not AFIB", 500)),
  levels = c("AFIB", "not AFIB")
)

# Random 80/20 split within each known group
set.seed(42)

afib_rows <- which(truth == "AFIB")
not_afib_rows <- which(truth == "not AFIB")

train_rows <- c(
  sample(afib_rows, 400),
  sample(not_afib_rows, 400)
)

validation_rows <- setdiff(seq_len(nrow(x)), train_rows)

x_train <- x[train_rows, , drop = FALSE]
x_validation <- x[validation_rows, , drop = FALSE]

truth_train <- truth[train_rows]
truth_validation <- truth[validation_rows]

print(dim(x_train))             # Expected: 800 x 4000
print(dim(x_validation))        # Expected: 200 x 4000
print(table(truth_train))       # Expected: 400 in each group
print(table(truth_validation))  # Expected: 100 in each group

# Standardize using training data only
x_train_scaled <- scale(x_train)

# Apply the training-set scaling values to the validation data
x_validation_scaled <- scale(
  x_validation,
  center = attr(x_train_scaled, "scaled:center"),
  scale = attr(x_train_scaled, "scaled:scale")
)

# Fit two-cluster k-means on the training ECG measurements
set.seed(0)

km <- kmeans(
  x_train_scaled,
  centers = 2,
  nstart = 5,
  iter.max = 50
)

# Review the training clusters
cluster_results <- tibble(
  row = train_rows,
  cluster = km$cluster
)

print(head(cluster_results))
print(table(cluster_results$cluster))

# Compare training labels with clusters to identify the AFib cluster
# The labels are not inputs to k-means.
training_tab <- table(
  truth = truth_train,
  cluster = km$cluster
)

print(training_tab)

afib_cluster <- as.integer(
  colnames(training_tab)[which.max(training_tab["AFIB", ])]
)

# Check training-set assignments using the nearest cluster
training_prediction <- ifelse(
  km$cluster == afib_cluster,
  "AFIB",
  "not AFIB"
)

print(table(
  truth = truth_train,
  predicted = training_prediction
))

# Calculate validation readings' squared distances to both cluster centers
validation_distances <- sapply(seq_len(nrow(km$centers)), function(j) {
  rowSums(
    sweep(x_validation_scaled, 2, km$centers[j, ], FUN = "-")^2
  )
})

# Apply a 90% AFib margin to validation predictions
other_cluster <- setdiff(seq_len(nrow(km$centers)), afib_cluster)

d_afib <- validation_distances[, afib_cluster]
d_not_afib <- validation_distances[, other_cluster]

margin <- 10

validation_prediction <- ifelse(
  d_afib <= (1 + margin) * d_not_afib,
  "AFIB",
  "not AFIB"
)

# Check validation results
validation_results <- tibble(
  row = validation_rows,
  truth = truth_validation,
  predicted = validation_prediction
)

print(validation_results)

validation_tab <- table(
  truth = truth_validation,
  predicted = validation_prediction
)

print(validation_tab)

# Calculate validation agreement and error counts
validation_accuracy <- mean(
  validation_prediction == as.character(truth_validation)
)

false_negatives <- sum(
  truth_validation == "AFIB" & validation_prediction == "not AFIB"
)

false_positives <- sum(
  truth_validation == "not AFIB" & validation_prediction == "AFIB"
)

print(paste("Validation agreement:", round(validation_accuracy * 100, 1), "%"))
print(paste("False negatives:", false_negatives))
print(paste("False positives:", false_positives))

# Plot validation predictions against the known groups
plot_data <- as.data.frame(validation_tab) %>%
  group_by(truth) %>%
  mutate(percent = Freq / sum(Freq) * 100)

print(
  ggplot(plot_data, aes(x = predicted, y = truth, fill = Freq)) +
    geom_tile(color = "white", linewidth = 1) +
    geom_text(aes(label = sprintf("%d\n%.1f%%", Freq, percent)), size = 5) +
    scale_fill_gradient(low = "#EAF2F8", high = "#21618C") +
    labs(
      title = "K-means validation results",
      subtitle = sprintf(
        "Validation agreement: %.1f%% (90%% AFib margin)",
        validation_accuracy * 100
      ),
      x = "Predicted group",
      y = "Known group",
      fill = "Readings",
      caption = "The cluster-to-AFib mapping uses training labels; validation labels are used for comparison."
    ) +
    theme_minimal(base_size = 13)
)

#validation ----
# Counts from the validation confusion table
true_positives <- validation_tab["AFIB", "AFIB"]
false_negatives <- validation_tab["AFIB", "not AFIB"]
false_positives <- validation_tab["not AFIB", "AFIB"]
true_negatives <- validation_tab["not AFIB", "not AFIB"]

# Calculate validation metrics
accuracy <- 100 * (true_positives + true_negatives) /
  sum(validation_tab)

sensitivity <- 100 * true_positives /
  (true_positives + false_negatives)

specificity <- 100 * true_negatives /
  (true_negatives + false_positives)

# Print a compact summary
cluster_summary <- tibble(
  Measure = c(
    "Number of training readings",
    "Number of validation readings",
    "Number of k-means clusters",
    "AFib margin",
    "True positives",
    "False negatives",
    "False positives",
    "True negatives",
    "Validation accuracy",
    "AFib sensitivity",
    "Non-AFib specificity"
  ),
  Result = c(
    as.character(nrow(x_train)),
    as.character(nrow(x_validation)),
    as.character(nrow(km$centers)),
    paste0(round(margin * 100), "%"),
    as.character(true_positives),
    as.character(false_negatives),
    as.character(false_positives),
    as.character(true_negatives),
    paste0(round(accuracy, 1), "%"),
    paste0(round(sensitivity, 1), "%"),
    paste0(round(specificity, 1), "%")
  )
)

print(cluster_summary)