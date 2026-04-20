library(tidyverse)
library(minpack.lm)

input_file <- "analysis_results_norm.csv"
max_damage_considered <- 1000

# ----------------------------
# Per-model damage limits
# ----------------------------
max_damage_by_model <- c(
  "gpt2" = 0.01,
  "allenai/Olmo-3-1025-7B" = 0.01,
  "mistralai/Mistral-7B-v0.1" = 0.001
)

measures <- c(
  "Sent Length (avg)",
  # "Sent Complexity (avg)",
  # "Perplexity (avg)",
  "Novelty (n=4)",
  "Syntactic Delta PPL",
  "Semantic Delta PPL",
  "Discourse Delta PPL"
)

# logistic (1 -> 0)
logistic_fn <- function(x, x0, k) {
  1 / (1 + exp(k * (x - x0)))
}

df <- read_csv(input_file)

# ----------------------------
# Reshape + apply per-model damage filtering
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
    damage_amount = pmax(damage_amount, 0),
    model_intervention = paste(model_name, intervention, sep = " | ")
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
# Fit logistic curves per facet
# ----------------------------
fits <- df_long %>%
  group_by(measure, model_name, intervention, model_intervention) %>%
  group_modify(~{
    
    d <- .x
    if (nrow(d) < 5) return(tibble())
    
    # initial guesses
    start_x0 <- median(d$damage_amount, na.rm = TRUE)
    start_k <- 1
    
    fit <- tryCatch(
      nlsLM(
        value ~ 1 / (1 + exp(k * (damage_amount - x0))),
        data = d,
        start = list(x0 = start_x0, k = start_k),
        control = nls.lm.control(maxiter = 100)
      ),
      error = function(e) NULL
    )
    
    if (is.null(fit)) return(tibble())
    
    coefs <- coef(fit)
    
    # predictions + error
    preds <- logistic_fn(d$damage_amount, coefs["x0"], coefs["k"])
    rmse <- sqrt(mean((d$value - preds)^2, na.rm = TRUE))
    
    # console output
    cat("\n----------------------\n")
    cat("Measure:", .y$measure, "\n")
    cat("Model:", .y$model_name, "\n")
    cat("Intervention:", .y$intervention, "\n")
    cat("Midpoint (x0):", coefs["x0"], "\n")
    cat("Steepness (k):", coefs["k"], "\n")
    cat("RMSE:", rmse, "\n")
    
    x_seq <- seq(
      min(d$damage_amount, na.rm = TRUE),
      max(d$damage_amount, na.rm = TRUE),
      length.out = 100
    )
    
    tibble(
      measure = unique(d$measure),
      model_name = unique(d$model_name),
      intervention = unique(d$intervention),
      model_intervention = unique(d$model_intervention),
      damage_amount = x_seq,
      fitted = logistic_fn(x_seq, coefs["x0"], coefs["k"])
    )
  })

# ----------------------------
# Plot
# ----------------------------
p <- ggplot(df_long, aes(x = damage_amount, y = value)) +
  geom_point(alpha = 0.5, size = 1) +
  geom_line(
    data = fits,
    aes(x = damage_amount, y = fitted),
    color = "red",
    linewidth = 0.7
  ) +
  scale_x_log10() +
  facet_grid(
    rows = vars(measure),
    cols = vars(model_intervention)
  ) +
  labs(
    x = "Damage (log scale)",
    y = "Measure"
  ) +
  theme_minimal() +
  theme(
    strip.text = element_text(size = 7),
    axis.text.x = element_text(angle = 45, hjust = 1)
  )

print(p)