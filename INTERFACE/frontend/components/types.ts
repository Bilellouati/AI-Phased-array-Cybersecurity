export interface MethodResult {
  pattern_db: number[];
  time_us: number;
  gain_desired_db: number;
  null_depths_db: number[];
  worst_null_db: number;
  sinr_db: number;
}

export interface RunResponse {
  theta: number[];
  desired: number;
  jammers: number[];
  fcnn: MethodResult;
  lcmv: MethodResult;
  speedup: number;
  timing_repeats: number;
}

export interface Config {
  num_elements: number;
  spacing_wavelengths: number;
  frequency_hz: number;
  k_max: number;
  theta_min: number;
  theta_max: number;
  min_separation: number;
  noise_power: number;
  jammer_power: number;
  timing_repeats: number;
  model_name?: string;
  layer_sizes?: number[];
  num_parameters?: number;
}

export const COLORS = { nn: "#0891b2", lcmv: "#f59e0b", jam: "#e11d48", user: "#059669" };
