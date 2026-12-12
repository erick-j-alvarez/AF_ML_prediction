folder <- "C:/Users/azhai/Downloads/564 Machine Learning"

library(tidyverse)
set.seed(0)
#Opening stuff up
ecg = read_csv("C:/Users/azhai/Downloads/564 Machine Learning/labeled_data.csv",
                show_col_types = FALSE)
dim(ecg)

#numeric matric
x = as.matrix(ecg)
storage.mode(x) = "double"

sum(is.na(x))

#standardize measurments
x_scaled = scale(x)

#k-means creates two clusters
set.seed(0)

km <- kmeans(x_scaled,
             centers = 2,
             nstart = 5,
             iter.max = 50)
#What cluster does each row belong to?
cluster_results <- tibble(
  row = 1:nrow(x),
  cluster = km$cluster
)

cluster_results
table(cluster_results$cluster)

#checking
truth <- factor(c(rep("AFIB", 500), rep("not AFIB", 500)))

table(truth, cluster = km$cluster)

#plotting
library(tidyverse)

tab <- table(truth, cluster = km$cluster)

plot_data <- as.data.frame(tab) %>%
  group_by(truth) %>%
  mutate(percent = Freq / sum(Freq) * 100)

agreement <- 100 * sum(apply(tab, 2, max)) / sum(tab)

ggplot(plot_data, aes(x = cluster, y = truth, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%d\n%.1f%%", Freq, percent)), size = 5) +
  scale_fill_gradient(low = "#EAF2F8", high = "#21618C") +
  labs(
    title = "K-means clusters compared with known ECG groups",
    subtitle = sprintf("Post-hoc cluster agreement: %.1f%%", agreement),
    x = "K-means cluster",
    y = "Known ECG group",
    fill = "Readings",
    caption = "Percentages are within each known group; labels were not used to create the clusters."
  ) +
  theme_minimal(base_size = 13)

#attempting another plot ----
library(tidyverse)

# Known groups, kept separate from the data used for clustering
truth <- factor(
  c(rep("AFIB", 500), rep("not AFIB", 500)),
  levels = c("AFIB", "not AFIB")
)

# Match the arbitrary cluster numbers to the known groups
tab <- table(truth, cluster = km$cluster)
afib_cluster <- as.integer(colnames(tab)[which.max(tab["AFIB", ])])

predicted <- ifelse(km$cluster == afib_cluster, "AFIB", "not AFIB")

# Label each row by its outcome
outcomes <- tibble(
  row = seq_along(truth),
  truth = truth,
  predicted = predicted
) %>%
  mutate(category = case_when(
    truth == "AFIB" & predicted == "AFIB" ~ "True positive",
    truth == "not AFIB" & predicted == "AFIB" ~ "False positive",
    truth == "AFIB" & predicted == "not AFIB" ~ "False negative",
    TRUE ~ "True negative"
  )) %>%
  mutate(category = factor(
    category,
    levels = c("True positive", "False positive",
               "False negative", "True negative")
  ))

# Select the first ECG row/random row in each category
set.seed(43)

examples <- outcomes %>%
  group_by(category) %>%
  slice_sample(n = 1) %>%
  ungroup()

print(examples)


plot_data <- purrr::map_dfr(seq_len(nrow(examples)), function(i) {
  row_number <- examples$row[i]
  
  tibble(
    row = row_number,
    category = as.character(examples$category[i]),
    seconds = (seq_len(ncol(x)) - 1) / 400,
    amplitude = as.numeric(x[row_number, ])
  )
})

ggplot(plot_data, aes(x = seconds, y = amplitude)) +
  geom_line(color = "#1F4E79", linewidth = 0.35) +
  facet_wrap(~category, ncol = 2) +
  labs(
    title = "ECG examples by k-means outcome",
    x = "Time (seconds)",
    y = "ECG amplitude"
  ) +
  theme_bw()

count(outcomes, category)

# Plot one random known AFib sample and one known non-AFib sample ----
set.seed(7)

example_rows <- tibble(
  row = c(
    sample(which(truth == "AFIB"), 1),
    sample(which(truth == "not AFIB"), 1)
  ),
  group = c("AFib", "Not AFib")
)

waveform_data <- purrr::map_dfr(seq_len(nrow(example_rows)), function(i) {
  row_number <- example_rows$row[i]
  
  tibble(
    group = example_rows$group[i],
    seconds = (seq_len(ncol(x)) - 1) / 400,
    amplitude = as.numeric(x[row_number, ])
  )
})

print(example_rows)  # Shows which rows were plotted

ggplot(waveform_data, aes(x = seconds, y = amplitude, color = group)) +
  geom_line(linewidth = 0.35) +
  facet_wrap(~group, ncol = 1) +
  scale_color_manual(values = c(
    "Afib" = "#1F77B4",
    "Not AFib" = "#2F5597"
  )) +
  labs(
    title = "Example ECG readings",
    x = "Time (seconds)",
    y = "ECG amplitude"
  ) +
  theme_bw() +
  theme(
    legend.position = "none",
    plot.title = element_text(color = "#174A7E", face = "bold"),
    strip.background = element_rect(fill = "#DCEEFF", color = "#174A7E"),
    strip.text = element_text(color = "#174A7E", face = "bold")
  )