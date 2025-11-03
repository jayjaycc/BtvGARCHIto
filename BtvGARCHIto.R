---
  #Title: "BtvGARCH-Ito Model for Volatility Analysis"
  #author: "Pathairat Pastpipatkul & Htwe Ko"
  #date: "2025-01-01"
  #date-modified: "2025-06-01"
  ---

#Load Packages
library(ggplot2)
library(dplyr)
library(tidyr)
library(cmdstanr)
library(posterior)

#Fix Toolchain
cat("Checking and fixing the CmdStan toolchain...\n")
cmdstanr::check_cmdstan_toolchain(fix = TRUE)


#Install CMDstanR
cmdstan_path <- get0("CMDSTAN_HOME", envir = as.environment("package:cmdstanr"))
if (is.null(cmdstan_path)) {
  cat("CmdStan not found. Installing now...\n")
  install_cmdstan()
  cmdstan_path <- get0("CMDSTAN_HOME", envir = as.environment("package:cmdstanr"))
}
cat("CmdStan is located at:", cmdstan_path, "\n")


#Define BtvGARCH-Ito Model

model_code <- "
functions {
  real my_fmax(real x, real y) {
    return x > y ? x : y;
  }
}

data {
  int<lower=1> N;
  vector[N] RV;
  vector[N] JV;
  real lambda_omega_L;
}

parameters {
  real<lower=0, upper=1> omega_0;
  real<lower=0, upper=1> alpha_0;
  real<lower=0, upper=1> beta_0;
  real<lower=0, upper=1> gamma_0;

  real<lower=0> sigma_omega;
  real<lower=0> sigma_alpha;
  real<lower=0> sigma_beta;
  real<lower=0> sigma_gamma;
  real<lower=0> sigma_RV;

  vector[N] omega_tilde;
  vector[N] alpha_tilde;
  vector[N] beta_tilde;
  vector[N] gamma_tilde;
}

transformed parameters {
  vector[N] omega_raw;
  vector[N] alpha_raw;
  vector[N] beta_raw;
  vector[N] gamma_raw;

  omega_raw[1] = logit(omega_0) + 0.01 * omega_tilde[1];
  alpha_raw[1] = logit(alpha_0) + 0.01 * alpha_tilde[1];
  beta_raw[1]  = logit(beta_0)  + 0.01 * beta_tilde[1];
  gamma_raw[1] = logit(gamma_0) + 0.01 * gamma_tilde[1];

  for (t in 2:N) {
    omega_raw[t] = omega_raw[t-1] + sigma_omega * omega_tilde[t];
    alpha_raw[t] = alpha_raw[t-1] + sigma_alpha * alpha_tilde[t];
    beta_raw[t]  = beta_raw[t-1]  + sigma_beta  * beta_tilde[t];
    gamma_raw[t] = gamma_raw[t-1] + sigma_gamma * gamma_tilde[t];
  }

  vector<lower=0, upper=1>[N] omega_g = inv_logit(omega_raw);
  vector<lower=0, upper=1>[N] alpha_g = inv_logit(alpha_raw);
  vector<lower=0, upper=1>[N] beta_g  = inv_logit(beta_raw);
  vector<lower=0, upper=1>[N] gamma   = inv_logit(gamma_raw);

  vector[N] h;
  real eps = 1e-6;
  h[1] = (omega_g[1] + beta_g[1] * lambda_omega_L) / my_fmax(eps, 1 - alpha_g[1] - gamma[1]);

  for (t in 2:N) {
    h[t] = omega_g[t] + gamma[t] * h[t-1] + alpha_g[t] * RV[t-1] + beta_g[t] * JV[t-1];
  }
}

model {
  omega_0 ~ normal(0.3, 0.1);
  alpha_0 ~ normal(0.1, 0.05);
  beta_0  ~ normal(0.05, 0.02);
  gamma_0 ~ normal(0.6, 0.05);

  sigma_omega ~ cauchy(0, 0.1);
  sigma_alpha ~ cauchy(0, 0.1);
  sigma_beta  ~ cauchy(0, 0.1);
  sigma_gamma ~ cauchy(0, 0.1);
  sigma_RV    ~ cauchy(0, 0.2);

  omega_tilde ~ std_normal();
  alpha_tilde ~ std_normal();
  beta_tilde  ~ std_normal();
  gamma_tilde ~ std_normal();

  RV ~ normal(h, sigma_RV);
}

generated quantities {
  vector[N] omega_g_save = inv_logit(omega_raw);
  vector[N] alpha_g_save = inv_logit(alpha_raw);
  vector[N] beta_g_save  = inv_logit(beta_raw);
  vector[N] gamma_save   = inv_logit(gamma_raw);
}
"

write(model_code, "model_ncp.stan")

#Data Simulation

set.seed(123)
n <- 100
t <- 1:n
JV <- runif(n, 0, 0.2)
lambda_omega_L <- median(JV)

omega_true <- 0.3 + 0.1 * sin(2 * pi * t / n)
alpha_true <- 0.1 + 0.05 * sin(4 * pi * t / n)
beta_true  <- 0.05 + 0.03 * sin(6 * pi * t / n)
gamma_true <- 0.6 + 0.05 * cos(2 * pi * t / n)

h_true <- numeric(n)
h_true[1] <- (omega_true[1] + beta_true[1] * lambda_omega_L) /
  max(1e-6, 1 - alpha_true[1] - gamma_true[1])

for (i in 2:n) {
  h_true[i] <- omega_true[i] + gamma_true[i] * h_true[i-1] +
    alpha_true[i] * h_true[i-1] + beta_true[i] * JV[i-1]
}

RV <- rnorm(n, mean = h_true, sd = 0.1)

data_list <- list(N = n, RV = RV, JV = JV, lambda_omega_L = lambda_omega_L)


#Compile the mode
mod <- cmdstan_model("model_ncp.stan")
print(mod)

#Fit the model

fit <- mod$sample(
  data = data_list,
  seed = 123,
  chains = 4,
  parallel_chains = 4,
  iter_warmup = 500,
  iter_sampling = 1000,
  adapt_delta = 0.95,
  max_treedepth = 12
)

#print the summary results
if ("CmdStanMCMC" %in% class(fit)) {
  summary_fit <- fit$summary()
  print(head(summary_fit, 10))  # Show first 10 rows
} else {
  stop("Fit object is invalid! Check compilation/sampling errors.")
}

#Check Diagnostics

fit$diagnostic_summary()
fit$cmdstan_diagnose()

#Extract only time-varying parameters

params <- c("omega_g_save", "alpha_g_save", "beta_g_save", "gamma_save", "h")
draws_df <- as_draws_df(fit$draws(variables = params))

#Convert to long format with parameter name and time
draws_long <- draws_df %>%
  pivot_longer(cols = everything(), names_to = "param", values_to = "value") %>%
  mutate(
    time = as.integer(gsub(".*\\[|\\]", "", param)),
    name = sub("\\[.*", "", param)
  )

#Compute posterior means and 95% credible intervals

summary_stats <- draws_long %>%
  group_by(name, time) %>%
  summarise(
    mean = mean(value),
    lower = quantile(value, 0.025),
    upper = quantile(value, 0.975),
    .groups = "drop"
  )


ggplot(filter(summary_stats, name == "omega_g_save"), aes(x = time, y = mean)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "lightblue", alpha = 0.4) +
  geom_line(color = "blue") +
  labs(title = "Omega (time-varying)", x = "Time", y = "Value") +
  theme_minimal()


ggplot(filter(summary_stats, name == "alpha_g_save"), aes(x = time, y = mean)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "lightgreen", alpha = 0.4) +
  geom_line(color = "darkgreen") +
  labs(title = "Alpha (time-varying)", x = "Time", y = "Value") +
  theme_minimal()

ggplot(filter(summary_stats, name == "beta_g_save"), aes(x = time, y = mean)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "lightcoral", alpha = 0.4) +
  geom_line(color = "red3") +
  labs(title = "Beta (time-varying)", x = "Time", y = "Value") +
  theme_minimal()

ggplot(filter(summary_stats, name == "gamma_save"), aes(x = time, y = mean)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "plum", alpha = 0.4) +
  geom_line(color = "purple") +
  labs(title = "Gamma (time-varying)", x = "Time", y = "Value") +
  theme_minimal()


ggplot(filter(summary_stats, name == "h"), aes(x = time, y = mean)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "gray80", alpha = 0.4) +
  geom_line(color = "black") +
  labs(title = "Latent Volatility (h)", x = "Time", y = "Value") +
  theme_minimal()

#add true parameters

true_df <- data.frame(
  time = 1:n,
  omega_true = omega_true,
  alpha_true = alpha_true,
  beta_true  = beta_true,
  gamma_true = gamma_true,
  h_true     = h_true
)


#Pivot longer to match summary format
true_long <- pivot_longer(true_df, -time, names_to = "name", values_to = "true")

#Match naming with summary_stats

true_long$name <- recode(true_long$name,
                         omega_true = "omega_g_save",
                         alpha_true = "alpha_g_save",
                         beta_true  = "beta_g_save",
                         gamma_true = "gamma_save",
                         h_true     = "h"
)

#Merge summary with true values
summary_stats_with_true <- left_join(summary_stats, true_long, by = c("name", "time"))

#True vs. BtvGARCH-Ito estimated values Plots

ggplot(filter(summary_stats_with_true, name == "omega_g_save"), aes(x = time)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "lightblue", alpha = 0.4) +
  geom_line(aes(y = mean), color = "blue", size = 1) +
  geom_line(aes(y = true), color = "black", linetype = "dashed", size = 0.9) +
  labs(title = "Baseline Volatility (omega_tv) (Posterior vs. True)", y = "Value") +
  theme_minimal()

ggplot(filter(summary_stats_with_true, name == "alpha_g_save"), aes(x = time)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "lightgreen", alpha = 0.4) +
  geom_line(aes(y = mean), color = "darkgreen", size = 1) +
  geom_line(aes(y = true), color = "black", linetype = "dashed", size = 0.9) +
  labs(title = "Realized Volatility (alpha_tv) (Posterior vs. True)", y = "Value") +
  theme_minimal()

ggplot(filter(summary_stats_with_true, name == "beta_g_save"), aes(x = time)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "lightcoral", alpha = 0.4) +
  geom_line(aes(y = mean), color = "red3", size = 1) +
  geom_line(aes(y = true), color = "black", linetype = "dashed", size = 0.9) +
  labs(title = "Jump Variation (Beta_tv) (Posterior vs. True)", y = "Value") +
  theme_minimal()

ggplot(filter(summary_stats_with_true, name == "gamma_save"), aes(x = time)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "plum", alpha = 0.4) +
  geom_line(aes(y = mean), color = "purple", size = 1) +
  geom_line(aes(y = true), color = "black", linetype = "dashed", size = 0.9) +
  labs(title = "Lagged Variance (Gamma_tv) (Posterior vs. True)", y = "Value") +
  theme_minimal()

ggplot(filter(summary_stats_with_true, name == "h"), aes(x = time)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "gray80", alpha = 0.4) +
  geom_line(aes(y = mean), color = "black", size = 1) +
  geom_line(aes(y = true), color = "red", linetype = "dashed", size = 0.9) +
  labs(title = "Latent Volatility (h_t) (Posterior vs. True)", y = "Value") +
  theme_minimal()

#Compute error metrics

error_metrics <- summary_stats_with_true %>%
  group_by(name) %>%
  summarise(
    MSE = mean((mean - true)^2),
    RMSE = sqrt(MSE),
    MAE = mean(abs(mean - true)),
    .groups = "drop"
  )
print(error_metrics)

#Trace plot of Omega
df_draws <- fit$draws(format = "df")
param_vars_df <- grep("^omega_raw", colnames(df_draws), value = TRUE)
df_sub <- df_draws[, param_vars_df[1:5]] # Subset data.frame
mat_draws <- as.matrix(df_sub) # Convert to matrix for bayesplot
bayesplot::mcmc_trace(mat_draws) + ggtitle("Traceplots for omega_raw (first 5 time points)")

