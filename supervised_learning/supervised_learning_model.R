library(tidyverse)
library(keras3)
library(tensorflow)

####################################################################################################
####################################################################################################
# SUPERVISED LEARNING 
####################################################################################################
####################################################################################################

# DATA PRE-PROCESSING 
train_data <- read_csv("../archive/traindata.csv")
test_data <- read_csv("../archive/testdata.csv")

# confirm files follow all expected dimensions and are only num data type 
stopifnot(
  nrow(train_data) == 20000,
  ncol(train_data) == 4000,
  nrow(test_data) == 10000,
  ncol(test_data) == 4000,
  all(vapply(train_data, is.numeric, logical(1))),
  all(vapply(test_data, is.numeric, logical(1)))
)

# verifies that there are no NA or inf values 
stopifnot(
  all(is.finite(as.matrix(train_data))),
  all(is.finite(as.matrix(test_data)))
)

####################################################################################################

# PREPARING DATA 
# signal data for the first 1000 recordings of train_data (we know the labels for this data)
labeled_ecg_signals <- as.matrix(train_data[1:1000, ])

# 1 = AFib, 0 = healthy 
afib_status <- c(rep(1L, 500), rep(0L, 500))

# the remaining ECG signals in train_data (unlabeled)
unlabeled_ecg_signals <- as.matrix(train_data[1001:20000, ])

# the unlabeled ECG signals in test_data (unlabeled)
unlabeled_test_ecg_signals <- as.matrix(test_data)

set.seed(0)
tensorflow::set_random_seed(0)

# shuffle row indices within each class 
afib_rows <- sample(which(afib_status == 1L))
healthy_rows <- sample(which(afib_status == 0L))

# split each class: 350 (70%) train, 75 (15%) validation, 75 (15%) test 
train_idx <- c(afib_rows[1:350], healthy_rows[1:350])
val_idx <- c(afib_rows[351:425], healthy_rows[351:425])
test_idx <- c(afib_rows[426:500], healthy_rows[426:500])

# select signal rows for each dataset
# drop = FALSE maintains matrix structure for sake of CNN function
train_ecg_signals <- labeled_ecg_signals[train_idx, , drop = FALSE] 
val_ecg_signals <- labeled_ecg_signals[val_idx, , drop = FALSE]
test_ecg_signals <- labeled_ecg_signals[test_idx, , drop = FALSE]

# select corresponding class labels for each dataset
train_afib_status <- afib_status[train_idx]
val_afib_status <- afib_status[val_idx]
test_afib_status <- afib_status[test_idx]

# reshapes ECG matrix into 3D format for 1D CNN expected input 
to_model_input <- function(ecg_signals) {
  array_reshape(
    ecg_signals,
    c(nrow(ecg_signals), ncol(ecg_signals), 1)
    )
}

# ECG recordings x time points x signal channel 
train_model_input <- to_model_input(train_ecg_signals)
val_model_input <- to_model_input(val_ecg_signals)
test_model_input <- to_model_input(test_ecg_signals)

####################################################################################################

# SUPERVISED LEARNING MODEL DESIGN 
supervised_afib_model <- keras_model_sequential(input_shape = c(4000, 1)) |>
  layer_conv_1d(
    filters = 16, kernel_size = 9,
    padding = "same", activation = "relu"
  ) |>
  layer_max_pooling_1d(pool_size = 4) |>
  layer_conv_1d(
    filters = 32, kernel_size = 9,
    padding = "same", activation = "relu"
  ) |>
  layer_max_pooling_1d(pool_size = 4) |>
  layer_conv_1d(
    filters = 64, kernel_size = 9,
    padding = "same", activation = "relu"
  ) |>
  layer_global_average_pooling_1d() |>
  layer_dropout(rate = 0.3) |>
  layer_dense(units = 1, activation = "sigmoid")

supervised_afib_model |> compile(
  optimizer = optimizer_adam(learning_rate = 0.001),
  loss = "binary_crossentropy",
  metrics = c("accuracy", "AUC")
)

####################################################################################################

# TRAINING AND VALIDATION 
# train only using data with labels 
supervised_history <- supervised_afib_model |> fit(
  train_model_input,
  train_afib_status,
  validation_data = list(
    val_model_input,
    val_afib_status
  ),
  epochs = 50,
  batch_size = 32,
  callbacks = list(
    callback_early_stopping(
      monitor = "val_loss",
      patience = 8,
      restore_best_weights = TRUE
    )
  )
)

####################################################################################################

# TESTING 
# evaluate on labeled test data 
supervised_afib_model |>
  evaluate(test_model_input, test_afib_status, verbose = 0)

# calculate AFib probabilities
supervised_test_probabilities <- as.numeric(
  supervised_afib_model |> predict(test_model_input, verbose = 0)
)

supervised_test_predictions <- as.integer(supervised_test_probabilities >= 0.5)

# compare predicted classes with the known labels (confusion matrix)
supervised_test_confusion_matrix <- table(
  actual = factor(test_afib_status, levels = c(0, 1),
                  labels = c("Healthy", "AFib")),
  predicted = factor(supervised_test_predictions, levels = c(0, 1),
                     labels = c("Healthy", "AFib"))
)

supervised_test_confusion_matrix

####################################################################################################
####################################################################################################
# SEMI-SUPERVISED LEARNING 
####################################################################################################
####################################################################################################

# PSEUDO-LABEL TRAINING DATA EXTENSION
# PREDICT CLASSES FOR THE 19,000 UNLABELED TRAINING SIGNALS
predict_unlabeled_in_batches <- function(model, ecg_signals,
                                         batch_size = 256) {
  probabilities <- numeric(nrow(ecg_signals))
  batch_starts <- seq(1, nrow(ecg_signals), by = batch_size)
  
  for (batch_start in batch_starts) {
    batch_end <- min(batch_start + batch_size - 1, nrow(ecg_signals))
    batch_rows <- batch_start:batch_end
    
    batch_input <- to_model_input(
      ecg_signals[batch_rows, , drop = FALSE]
    )
    probabilities[batch_rows] <- as.numeric(
      model |> predict(batch_input, verbose = 0)
    )
  }
  probabilities
}

unlabeled_afib_probabilities <- predict_unlabeled_in_batches(
  supervised_afib_model,
  unlabeled_ecg_signals
)

# give all 19,000 samples a tentative class
# 1 = predicted AFib, 0 = predicted healthy
unlabeled_predicted_status <- as.integer(
  unlabeled_afib_probabilities >= 0.5
)

table(factor(
  unlabeled_predicted_status,
  levels = c(0, 1),
  labels = c("Predicted healthy", "Predicted AFib")
))

# select only high-confidence predictions
afib_pseudo_rows <- which(unlabeled_afib_probabilities >= 0.95)
healthy_pseudo_rows <- which(unlabeled_afib_probabilities <= 0.05)

# # keep up to 2,000 of the most confident predictions per class
max_pseudo_per_class <- 2000

afib_pseudo_rows <- afib_pseudo_rows[
  order(unlabeled_afib_probabilities[afib_pseudo_rows],
        decreasing = TRUE)
]
afib_pseudo_rows <- head(afib_pseudo_rows, max_pseudo_per_class)

healthy_pseudo_rows <- healthy_pseudo_rows[
  order(unlabeled_afib_probabilities[healthy_pseudo_rows])
]
healthy_pseudo_rows <- head(healthy_pseudo_rows, max_pseudo_per_class)

# # un-comment rows below and comment rows directly above, starting at "max_psuedo_per_class", to get non-constrained pseudo-labeled samples
# afib_pseudo_rows <- which(unlabeled_afib_probabilities >= 0.95)
# healthy_pseudo_rows <- which(unlabeled_afib_probabilities <= 0.05)

cat("High-confidence AFib predictions:", length(afib_pseudo_rows), "\n")
cat("High-confidence healthy predictions:", length(healthy_pseudo_rows), "\n")

# combine the pseudo-labeled signals and their predicted labels
pseudo_labeled_ecg_signals <- rbind(
  unlabeled_ecg_signals[afib_pseudo_rows, , drop = FALSE],
  unlabeled_ecg_signals[healthy_pseudo_rows, , drop = FALSE]
)

pseudo_afib_status <- c(
  rep(1L, length(afib_pseudo_rows)),
  rep(0L, length(healthy_pseudo_rows))
)

# add pseudo-labeled samples to the original labeled training data
combined_train_ecg_signals <- rbind(
  train_ecg_signals,
  pseudo_labeled_ecg_signals
)

combined_train_afib_status <- c(
  train_afib_status,
  pseudo_afib_status
)

combined_train_model_input <- to_model_input(
  combined_train_ecg_signals
)

# give the original known labels more weight than the model's predictions
train_sample_weights <- c(
  rep(1.0, length(train_afib_status)),
  rep(0.1, length(pseudo_afib_status))
)

# build a new model with the same architecture
tensorflow::set_random_seed(1)

pseudo_labeled_afib_model <- keras_model_sequential(
  input_shape = c(4000, 1)
) |>
  layer_conv_1d(
    filters = 16, kernel_size = 9,
    padding = "same", activation = "relu"
  ) |>
  layer_max_pooling_1d(pool_size = 4) |>
  layer_conv_1d(
    filters = 32, kernel_size = 9,
    padding = "same", activation = "relu"
  ) |>
  layer_max_pooling_1d(pool_size = 4) |>
  layer_conv_1d(
    filters = 64, kernel_size = 9,
    padding = "same", activation = "relu"
  ) |>
  layer_global_average_pooling_1d() |>
  layer_dropout(rate = 0.3) |>
  layer_dense(units = 1, activation = "sigmoid")

pseudo_labeled_afib_model |> compile(
  optimizer = optimizer_adam(learning_rate = 0.001),
  loss = "binary_crossentropy",
  metrics = c("accuracy", "AUC")
)

# train using combined pseudo-labeled dataset
# keep same validation set 
pseudo_labeled_history <- pseudo_labeled_afib_model |> fit(
  combined_train_model_input,
  combined_train_afib_status,
  sample_weight = train_sample_weights,
  validation_data = list(val_model_input, val_afib_status),
  epochs = 50,
  batch_size = 32,
  callbacks = list(
    callback_early_stopping(
      monitor = "val_loss",
      patience = 8,
      restore_best_weights = TRUE
    )
  )
)

# test model on same test set
pseudo_labeled_afib_model |>
  evaluate(test_model_input, test_afib_status, verbose = 0)

pseudo_labeled_test_probabilities <- as.numeric(
  pseudo_labeled_afib_model |>
    predict(test_model_input, verbose = 0)
)

pseudo_labeled_test_predictions <- as.integer(
  pseudo_labeled_test_probabilities >= 0.5
)

pseudo_labeled_test_confusion_matrix <- table(
  actual = factor(test_afib_status, levels = c(0, 1),
                  labels = c("Healthy", "AFib")),
  predicted = factor(pseudo_labeled_test_predictions, levels = c(0, 1),
                     labels = c("Healthy", "AFib"))
)

pseudo_labeled_test_confusion_matrix

####################################################################################################
####################################################################################################
# VISUALIZATION 
####################################################################################################
####################################################################################################

# SUPERVISED RESULTS 
supervised_plot_data <- as.data.frame(supervised_test_confusion_matrix) |>
  group_by(actual) |>
  mutate(percent = Freq / sum(Freq) * 100) |>
  ungroup()

supervised_accuracy <- sum(diag(supervised_test_confusion_matrix)) /
  sum(supervised_test_confusion_matrix)

# Healthy at top and AFib on the bottom 
supervised_plot_data$actual <- factor(
  supervised_plot_data$actual,
  levels = c("AFib", "Healthy")
)

supervised_confusion_plot <- ggplot(
  supervised_plot_data,
  aes(x = predicted, y = actual, fill = Freq)
) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(
    aes(label = sprintf("%d\n%.1f%%", Freq, percent)),
    size = 5
  ) +
  scale_fill_gradient(low = "#EAF2F8", high = "#21618C") +
  labs(
    title = "Supervised CNN: Predictions vs. Actual Labels",
    subtitle = sprintf("Test accuracy: %.1f%%", supervised_accuracy * 100),
    x = "Predicted Class",
    y = "Actual Class",
    fill = "Readings"
  ) +
  theme_minimal(base_size = 13)

ggsave(
  filename = "supervised_confusion_matrix.png",
  plot = supervised_confusion_plot,
  width = 8,
  height = 6,
  units = "in",
  dpi = 300
)

####################################################################################################

# SEMI-SUPERVISED RESULTS 
# you will want to change this plot's saved png title and add additional subtitles depending on if you are running the unconstrained or constrained pseudo-labeled code seen in rows 204 - 220
pseudo_labeled_plot_data <-
  as.data.frame(pseudo_labeled_test_confusion_matrix) |>
  group_by(actual) |>
  mutate(percent = Freq / sum(Freq) * 100) |>
  ungroup()

pseudo_labeled_accuracy <-
  sum(diag(pseudo_labeled_test_confusion_matrix)) /
  sum(pseudo_labeled_test_confusion_matrix)

# Healthy at top and AFib on the bottom 
pseudo_labeled_plot_data$actual <- factor(
  pseudo_labeled_plot_data$actual,
  levels = c("AFib", "Healthy")
)

pseudo_labeled_confusion_plot <- ggplot(
  pseudo_labeled_plot_data,
  aes(x = predicted, y = actual, fill = Freq)
) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(
    aes(label = sprintf("%d\n%.1f%%", Freq, percent)),
    size = 5
  ) +
  scale_fill_gradient(low = "#EAF2F8", high = "#21618C") +
  labs(
    title = "Pseudo-Labeled CNN: Predictions vs. Actual Labels",
    subtitle = sprintf(
      "Test accuracy: %.1f%%",
      pseudo_labeled_accuracy * 100
    ),
    x = "Predicted Class",
    y = "Actual Class",
    fill = "Readings"
  ) +
  theme_minimal(base_size = 13)

pseudo_labeled_confusion_plot

ggsave(
  filename = "pseudo_labeled_confusion_matrix_1.png",
  plot = pseudo_labeled_confusion_plot,
  width = 8,
  height = 6,
  units = "in",
  dpi = 300
)
