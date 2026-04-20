library(tidyverse)

input_file <- "analysis_results_norm.csv"

max_damage_considered <- 0.05

# ----------------------------
# Raw → clean model names mapping
# ----------------------------
model_map <- c(
  "allenai/Olmo-3-1025-7B" = "OLMo 3 7B",
  "gpt2" = "GPT-2",
  "mistralai/Mistral-7B-v0.1" = "Mistral 7B v0.1"
)

# ----------------------------
# Max damage per CLEAN model name
# ----------------------------
max_damage_by_model <- c(
  "OLMo 3 7B" = 0.01,
  "GPT-2" = 0.01,
  "Mistral 7B v0.1" = 0.001
)

measures <- c(
  "Novelty (n=4)",
  # "Syntactic Delta PPL",
  # "Semantic Delta PPL",
  # "Discourse Delta PPL"
)

# ----------------------------
# Load + clean + enforce order
# ----------------------------
df <- read_csv(input_file) %>%
  mutate(
    model_name = recode(model_name, !!!model_map),
    model_name = factor(model_name,
                        levels = c("OLMo 3 7B", "GPT-2", "Mistral 7B v0.1")
    )
  )

# ----------------------------
# Reshape + filter
# ----------------------------
df_long <- df %>%
  mutate(
    max_allowed_damage = max_damage_by_model[model_name],
    max_allowed_damage = ifelse(
      is.na(max_allowed_damage),
      max_damage_considered,
      max_allowed_damage
    )
  ) %>%
  filter(
    damage_amount <= max_damage_considered,
    damage_amount <= max_allowed_damage
  ) %>%
  mutate(
    damage_amount = pmax(damage_amount, 0)
  ) %>%
  pivot_longer(
    cols = all_of(measures),
    names_to = "measure",
    values_to = "value"
  ) %>%
  mutate(
    value = pmin(pmax(value, 0), 1)
  )

# ----------------------------
# Aggregate
# ----------------------------
df_avg <- df_long %>%
  group_by(measure, model_name, damage_amount) %>%
  summarise(
    value = mean(value, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(model_name, measure, damage_amount)

# ----------------------------
# Plot
# ----------------------------
p <- ggplot(df_avg, aes(x = damage_amount, y = value, color = measure)) +
  geom_point(alpha = 0.6, size = 1.2) +
  geom_line(aes(group = measure), linewidth = 0.9) +
  scale_x_log10() +
  facet_wrap(~ model_name) +
  labs(
    x = "Damage (log scale)",
    y = "Performance",
    color = "Measures"
  ) +
  theme_minimal(base_family = "serif") +
  theme(
    strip.text = element_text(size = 10),
    axis.text.x = element_text(angle = 45, hjust = 1)
  )

print(p)

# ----------------------------
# Save
# ----------------------------
ggsave(
  filename = "damage_measures_plot.pdf",
  plot = p,
  width = 6,
  height = 2.3,
  units = "in"
)