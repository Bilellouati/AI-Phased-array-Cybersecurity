export interface MethodResult {
  pattern_db: number[];
  time_us: number;
  gain_desired_db: number;
  null_depths_db: number[];
  worst_null_db: number;
  sinr_db: number;
  peak_theta: number;        // direction of the pattern maximum [deg]
  user_vs_peak_db: number;   // pattern level toward the user, relative to the maximum [dB]
}

export interface RunResponse {
  model: string;
  theta: number[];
  desired: number;
  jammers: number[];
  fcnn: MethodResult;
  lcmv: MethodResult;
  speedup: number;
  timing_repeats: number;
}

/** One trained network and the array it was trained on. */
export interface ModelInfo {
  key: string;                    // "step2" (uniform) or "step3" (non-uniform)
  label: string;                  // "Uniform" or "Non-uniform"
  geometry: "uniform" | "non_uniform";
  model_name: string;
  layer_sizes: number[];
  num_parameters: number;
  num_elements: number;
  frequency_hz: number;
  wavelength_cm: number;
  positions_wavelengths: number[]; // element positions from the first element [λ]
  gaps_wavelengths: number[];      // distances between neighbours [λ]
  length_wavelengths: number;
  k_max: number;
  theta_min: number;
  theta_max: number;
  min_separation: number;
  noise_power: number;
  jammer_power: number;
}

export interface Config {
  models: ModelInfo[];
  default: string;
  timing_repeats: number;
}

export const COLORS = { nn: "#0891b2", lcmv: "#f59e0b", jam: "#e11d48", user: "#059669" };
