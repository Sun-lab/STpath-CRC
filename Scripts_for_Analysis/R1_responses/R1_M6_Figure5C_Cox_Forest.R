#!/usr/bin/env Rscript

# R1 Major Comment 6: replace the underpowered stage-stratified KM curves
# with the continuous-distance Cox models reported in the manuscript.

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(survival)
})

args <- commandArgs(trailingOnly = TRUE)
input_file <- if (length(args) >= 1) args[[1]] else
  "/Users/scui2/Desktop/TCGA/TCGA_COAD/TCGA_COAD_Survival_Analysis/COAD_Distance_Clinical_Merged.csv"
output_dir <- if (length(args) >= 2) args[[2]] else
  "/Users/scui2/Desktop/STpath_COAD/Figures/R1_M6_Figure5C"

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

df <- read.csv(input_file, check.names = FALSE) %>%
  mutate(
    Stage_Group = case_when(
      ajcc_pathologic_tumor_stage %in%
        c("Stage I", "Stage IA", "Stage IB") ~ "Stage I",
      ajcc_pathologic_tumor_stage %in%
        c("Stage II", "Stage IIA", "Stage IIB") ~ "Stage II",
      ajcc_pathologic_tumor_stage %in%
        c("Stage III", "Stage IIIA", "Stage IIIB", "Stage IIIC") ~ "Stage III",
      ajcc_pathologic_tumor_stage == "Stage IV" ~ "Stage IV",
      TRUE ~ NA_character_
    ),
    Stage_Group = factor(
      Stage_Group,
      levels = c("Stage I", "Stage II", "Stage III", "Stage IV")
    )
  ) %>%
  filter(!is.na(Stage_Group))

metrics <- c(
  "Cancer_to_pan-APC_median",
  "Cancer_to_T_Cells_median",
  "Cancer_to_Stromal_median"
)
display_names <- c(
  "Tumor to pan-APC",
  "Tumor to T-cell",
  "Tumor to stromal"
)

fit_one <- function(metric, model_type) {
  model_df <- df
  model_df$distance <- model_df[[metric]]

  formula <- if (model_type == "Unadjusted") {
    Surv(PFI.time, PFI) ~ distance
  } else {
    Surv(PFI.time, PFI) ~
      distance + age_at_initial_pathologic_diagnosis + gender + Stage_Group
  }

  fit <- coxph(formula, data = model_df)
  fit_summary <- summary(fit)

  data.frame(
    metric = metric,
    model = model_type,
    HR = fit_summary$conf.int["distance", "exp(coef)"],
    lower95 = fit_summary$conf.int["distance", "lower .95"],
    upper95 = fit_summary$conf.int["distance", "upper .95"],
    p_value = fit_summary$coefficients["distance", "Pr(>|z|)"],
    n = fit$n,
    events = fit$nevent
  )
}

results <- bind_rows(lapply(seq_along(metrics), function(i) {
  bind_rows(
    fit_one(metrics[[i]], "Unadjusted"),
    fit_one(metrics[[i]], "Adjusted")
  ) %>%
    mutate(
      distance_label = display_names[[i]],
      distance_order = length(metrics) - i + 1
    )
}))

write.csv(
  results,
  file.path(output_dir, "Figure5C_Cox_forest_statistics.csv"),
  row.names = FALSE
)

results <- results %>%
  mutate(
    model = factor(model, levels = c("Unadjusted", "Adjusted")),
    y = distance_order + ifelse(model == "Unadjusted", 0.13, -0.13),
    result_label = sprintf("%.2f (%.2f–%.2f), p = %.3f",
                           HR, lower95, upper95, p_value)
  )

model_colors <- c("Unadjusted" = "#4D4D4D", "Adjusted" = "#0072B2")
model_shapes <- c("Unadjusted" = 21, "Adjusted" = 22)

make_plot <- function(colors) {
  ggplot(
    results,
    aes(y = .data$y, color = .data$model, shape = .data$model)
  ) +
    geom_vline(xintercept = 1, color = "#777777", linewidth = 0.55,
               linetype = "dashed") +
    geom_segment(
      aes(
        x = .data$lower95,
        xend = .data$upper95,
        yend = .data$y
      ),
      linewidth = 0.8,
      show.legend = FALSE
    ) +
    geom_point(
      aes(x = .data$HR, fill = .data$model),
      size = 3.0,
      stroke = 0.8
    ) +
    geom_text(
      aes(x = 1.60, label = .data$result_label),
      hjust = 0,
      color = "black",
      size = 3.2,
      fontface = "bold",
      family = "Helvetica",
      show.legend = FALSE
    ) +
    annotate(
      "text",
      x = 1.60,
      y = 3.55,
      label = "HR (95% CI), p value",
      hjust = 0,
      fontface = "bold",
      size = 3.3,
      family = "Helvetica"
    ) +
    scale_color_manual(values = colors, name = NULL) +
    scale_fill_manual(values = colors, name = NULL) +
    scale_shape_manual(values = model_shapes, name = NULL) +
    scale_y_continuous(
      breaks = c(3, 2, 1),
      labels = display_names,
      limits = c(0.55, 3.65)
    ) +
    scale_x_log10(
      breaks = c(0.9, 1.0, 1.2, 1.5),
      labels = c("0.9", "1.0", "1.2", "1.5"),
      limits = c(0.85, 2.65)
    ) +
    labs(
      title = "Spatial distance and progression-free interval",
      x = "Hazard ratio per unit increase in median directional distance",
      y = NULL,
      caption = paste0(
        "Adjusted models include age, sex, and AJCC stage. ",
        "Complete-case analysis: N = ", unique(results$n),
        "; ", unique(results$events), " PFI events."
      )
    ) +
    theme_classic(base_size = 10, base_family = "Helvetica") +
    theme(
      text = element_text(face = "bold", color = "black"),
      plot.title = element_text(size = 12, face = "bold", color = "black", hjust = 0),
      axis.title.x = element_text(size = 10, face = "bold", color = "black",
                                  margin = margin(t = 5)),
      axis.text.x = element_text(size = 9, face = "bold", color = "black"),
      axis.text.y = element_text(size = 10, face = "bold", color = "black"),
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      legend.position = "top",
      legend.justification = "left",
      legend.box.just = "left",
      legend.margin = margin(0, 0, 2, 0),
      legend.text = element_text(size = 10, face = "bold", color = "black"),
      plot.caption = element_text(size = 8, face = "bold", color = "black",
                                  hjust = 0, margin = margin(t = 5)),
      plot.margin = margin(5, 7, 5, 5)
    )
}

plot_color <- make_plot(model_colors)
plot_gray <- make_plot(c("Unadjusted" = "#555555", "Adjusted" = "#B0B0B0"))

ggsave(
  file.path(output_dir, "Figure5C_Cox_forest.png"),
  plot_color,
  width = 7.2,
  height = 3.2,
  dpi = 600,
  bg = "white"
)
ggsave(
  file.path(output_dir, "Figure5C_Cox_forest.pdf"),
  plot_color,
  width = 7.2,
  height = 3.2,
  device = cairo_pdf
)
ggsave(
  file.path(output_dir, "Figure5C_Cox_forest_grayscale.png"),
  plot_gray,
  width = 7.2,
  height = 3.2,
  dpi = 300,
  bg = "white"
)

print(results %>%
        select(distance_label, model, HR, lower95, upper95, p_value, n, events))
cat("\nSaved outputs to:", output_dir, "\n")
