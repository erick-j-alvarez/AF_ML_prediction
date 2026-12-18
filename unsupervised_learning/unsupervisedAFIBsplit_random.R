library(tidyverse)

# Read the ECG data
ecg <- read_csv(
  "C:/Users/azhai/Downloads/564 Machine Learning/labeled_data.csv",
  show_col_types = FALSE
)

print(dim(ecg))  # Expected: 1000 rows and 4000 columns

# Convert the ECG measurements to a numeric matrix
x <- as.matrix(ecg)
storage.mode(x) <- "double"

print(sum(is.na(x)))  # Ideally, this is 0

# Known groups, kept separate from the measurements
# Assumes rows 1-500 are AFIB and rows 501-1000 are not AFIB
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

print(dim(x_train))        # Expected: 800 x 4000
print(dim(x_validation))   # Expected: 200 x 4000
print(table(truth_train))  # Expected: 400 in each group
print(table(truth_validation))  # Expected: 100 in each group

# Standardize using training data only
x_train_scaled <- scale(x_train)

# Apply the training-set averages and standard deviations to validation data
x_validation_scaled <- scale(
  x_validation,
  center = attr(x_train_scaled, "scaled:center"),
  scale = attr(x_train_scaled, "scaled:scale")
)

# Fit k-means on training ECG measurements
set.seed(0)

km <- kmeans(
  x_train_scaled,
  centers = 2,
  nstart = 5,
  iter.max = 50
)

# See the cluster assigned to each training row
cluster_results <- tibble(
  row = train_rows,
  cluster = km$cluster
)

print(head(cluster_results))
print(table(cluster_results$cluster))

# Use training labels only to identify which cluster corresponds more closely to AFIB.
# These labels are not inputs to k-means.
training_tab <- table(
  truth = truth_train,
  cluster = km$cluster
)

print(training_tab)

afib_cluster <- as.integer(
  colnames(training_tab)[which.max(training_tab["AFIB", ])]
)

# Assign validation readings to their nearest training cluster center
distances <- sapply(seq_len(nrow(km$centers)), function(j) {
  rowSums(
    sweep(x_validation_scaled, 2, km$centers[j, ], FUN = "-")^2
  )
})

validation_cluster <- max.col(-distances)

# Map cluster numbers to AFIB/not AFIB using the training comparison
validation_prediction <- ifelse(
  validation_cluster == afib_cluster,
  "AFIB",
  "not AFIB"
)

# Check the validation results
validation_results <- tibble(
  row = validation_rows,
  truth = truth_validation,
  cluster = validation_cluster,
  predicted = validation_prediction
)

print(validation_results)
print(table(
  truth = validation_results$truth,
  predicted = validation_results$predicted
))

# Plot validation clusters against the known groups
tab <- table(
  truth = truth_validation,
  cluster = validation_cluster
)

plot_data <- as.data.frame(tab) %>%
  group_by(truth) %>%
  mutate(percent = Freq / sum(Freq) * 100)

agreement <- mean(
  validation_prediction == as.character(truth_validation)
) * 100

ggplot(plot_data, aes(x = cluster, y = truth, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%d\n%.1f%%", Freq, percent)), size = 5) +
  scale_fill_gradient(low = "#EAF2F8", high = "#21618C") +
  labs(
    title = "K-means clusters compared with known ECG groups",
    subtitle = sprintf("Validation agreement: %.1f%%", agreement),
    x = "K-means cluster",
    y = "Known ECG group",
    fill = "Readings",
    caption = "K-means was fit on training signals; validation labels were used only for comparison."
  ) +
  theme_minimal(base_size = 13)