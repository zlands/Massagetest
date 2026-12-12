File details
- participant data
- Camera-side files (one per trial)
<trial>_meta.json

Trial metadata. One record with keys:

name — trial name (e.g., P02-r-pre-inf-retest)
video — path to the tracked video on the acquisition PC
csv — path to the squares (tracker) output on the acquisition PC
rest_frame — frame used as the rest reference for computing cx_rest/cy_rest
fps — camera framerate (30 for these)
start_frame, end_frame — first/last frames included
n_events — how many event rows the operator marked (4 types × N pulls)
surface_* — surface-fit params if the surface step was run (null for this data)
<trial>_raw.csv — the big one

Per-frame per-speckle tracker output. One row per (frame, square_id).

frame, square_id, side_id, side (R/L), row, col (grid position)
cx, cy — current pixel position of that speckle
dx, dy, disp — per-frame deltas (from previous frame)
cx_rest, cy_rest — the speckle's rest position (from rest_frame)
dx_px, dy_px — current pixel offset from rest (cx − cx_rest, cy − cy_rest)
disp_px — hypot(dx_px, dy_px) — distance from rest in pixels
visible, conf — tracker confidence flags
event — optional event label on that frame
t_sec — camera time, offset from some zero
<trial>_thumbs.csv

Where the two thumbs (left/right of the probe) are at each event. Two rows per (pull, stage):

pull (1/2/3), stage (begin or hold), idx (1 or 2 = which thumb)
frame, x, y — pixel location of that thumb landmark
<trial>_events.csv

Per-pull event frames (operator-marked key moments). Four rows per pull:

pull, type (contact_start, hold_start, hold_end, contact_end), frame
<trial>_thumb_disp.csv

Pre-computed thumb motion (begin → hold) per pull. Two rows per pull (one per thumb):

Positions at begin and hold frames, delta in px/cm, angle
Also includes tissue-mean motion for comparison and thumb_minus_tissue
<trial>_pull_point_disp.csv

Per-speckle displacement from rest → hold frame, per pull:

pull, square_id, cx_rest, cy_rest, cx_hold, cy_hold, disp_px, disp_cm
<trial>_pull_summary.csv

One row per pull — camera-side summary:

Event frames + ramp_duration_s, mean_ramp_disp_cm, mean_ramp_vel_cm_per_s, hold_duration_s
Probe-side files
Copy_of_force_<session>_<timestamp>.csv — untrimmed, original

One session file that may contain multiple trials (R + L). Body/sensor frame, raw units, no world rotation yet:

Fx, Fy, Fz (force) and Tx, Ty, Tz (torque) — sensor frame
elapsed_ms — probe clock in milliseconds
Copy_of_flock_<session>_<timestamp>.csv — untrimmed, original

Magnetic tracker. Raw units (not cm), one row per sample:

x, y, z — raw flock position (divide by 5 to get cm)
roll, pitch, yaw — degrees, wraparound-prone
elapsed_ms — probe clock in milliseconds
<trial>_force_cleaned.csv — per-side cleaned

Trimmed to the window containing that trial's pulls. Already world-rotated:

t_s — probe time in seconds
Fx_raw/Fy_raw/Fz_raw, Tx_raw/Ty_raw/Tz_raw — original body-frame
Fx/Fy/Fz — body frame (same as raw, renamed)
Fx_g/Fy_g/Fz_g — world frame
Fmag_body/Fmag_global — 3D magnitudes
Fxy_body/Fxy_global — tangential magnitudes
contact_id — 0=idle, 1/2/3=pull windows (starts mid-engagement at F ≈ 6 N, not true rest)
<trial>_flock_cleaned.csv — per-side cleaned

Trimmed to the same window, resampled onto the force clock:

t_s — probe time (shared with force_cleaned)
sensor_x_cm/y/z — flock sensor position in cm (scale ÷ 5 applied, SG-smoothed)
yaw_rad/pitch_rad/roll_rad — Euler angles, unwrapped
tip_x_cm/y/z — probe tip after lever-arm correction (sensor + R @ L)
contact_id — matches the force file
Derived reference tables
<trial>_all_contacts.csv — pull windows into untrimmed force

One row per pull:

trial — original force filename (e.g., Copy of force_p02_prerinf2)
contact_id (1/2/3), start_idx, end_idx, peak_idx — sample indices into the untrimmed Copy_of_force file, NOT the cleaned per-side file
<trial>_delivery_metrics.csv — ground-truth reference

Per-pull mechanical summary — use these to validate your pipeline:

F_max_N — peak force (uses F_signal, usually Fxy_global)
d_peak_3D_cm — peak probe tip 3D displacement during the pull
d_at_Fmax_cm — probe tip displacement at the moment of peak force
F_at_dpeak_N, F_overshoot_N, t_to_Fmax_s, t_to_dpeak_s, duration_s
rate_dF_dt_N_per_s, rate_dd_dt_cm_per_s — loading-phase slopes
work_Ncm, impulse_Ns — integrals over the pull
<trial>_all_slopes.csv

Loading-phase stiffness slopes per pull × per force signal:

trial, contact_id, signal (Fxy_global/Fz_g/Fmag_global/Fz/Fxy_body)
slope_start_i_rel, slope_end_i_rel — sample range used for the fit (relative to pull start)
d_lo_cm, d_hi_cm — displacement range the slope spans
k_Ncm — stiffness in N/cm
<trial>_k_report.csv

Stiffness summary across the 3 pulls, per force signal:

signal, n_pulls, k_mean_Ncm, k_std_Ncm, CV_pct (coefficient of variation %), ci95_lo, ci95_hi (95% CI)
Quick plain-language summary
"The raw CSV" = per-frame per-speckle tracking (_raw.csv) — biggest file
"The events / thumbs" = operator landmarks (what happened when)
"The force" = either the untrimmed original (Copy_of_force_*) or the per-side cleaned (_force_cleaned)
"The flock" = probe orientation — same choice of untrimmed vs cleaned
"The contacts" (_all_contacts) = indices to find each pull in the untrimmed force
"The pull summary / point disp / thumb disp" = pre-computed per-pull numbers from the camera side
"The delivery / slopes / k_report" = pre-computed per-pull numbers from the probe side — the ground truth to match
