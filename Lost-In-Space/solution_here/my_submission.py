from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sgp4.api import SGP4_ERRORS, Satrec, jday


WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

PROP_DT_S = 0.25
MIN_SAMPLE_DT_S = 0.020
SLEW_SAMPLE_DT_S = 0.125
HOLD_SAMPLE_DT_S = 1.0
HOLD_PAD_S = 0.20
MIN_SLOW_SLEW_RATE_DPS = 0.10
MIN_SLOW_SLEW_RATE_RADPS = math.radians(MIN_SLOW_SLEW_RATE_DPS)
DESIGN_SLEW_RATE_DPS = 1.50
DESIGN_SLEW_RATE_RADPS = math.radians(DESIGN_SLEW_RATE_DPS)

DIRECT_POINTING_MAX_DEG = 57.5
EDGE_POINTING_MAX_DEG = 59.5
EDGE_SEARCH_DT_S = 0.25
EDGE_SEARCH_HALF_WINDOW_S = 45.0
EDGE_GRID_STEP_M = 2000.0
EDGE_OUTWARD_GUARD_M = 180000.0
EDGE_CROSS_GUARD_M = 90000.0
EDGE_MAX_POINTS_PER_TIME = 64

FINE_GRID_NX = 96
FINE_GRID_NY = 96
BEAM_WIDTH = 48
MAX_LOCAL_MINIMA = 2
NEIGHBOR_OFFSETS = (-2, -1, 0, 1, 2)
ROLL_COARSE_STEP_DEG = 15.0
ROLL_REFINE_DEG = (-7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5)
MAX_CENTER_CANDIDATES = 8
MOSAIC_SPACING_FACTOR = 0.65
MOSAIC_FALLBACK_SPACING_FACTOR = 0.65
DIRECT_CANDIDATE_FALLBACK_LIMIT = 8000
MIN_DIRECT_CLIP_AREA_M2 = 1.5e5
MIN_EDGE_CLIP_AREA_M2 = 2.0e4
EPS = 1e-9


@dataclass(frozen=True)
class OrbitState:
    t: float
    utc: datetime
    r_eci: np.ndarray
    v_eci: np.ndarray
    r_ecef: np.ndarray
    gmst_rad: float
    rot_ecef_to_eci: np.ndarray
    rot_eci_to_ecef: np.ndarray
    subsat_xy: np.ndarray


@dataclass(frozen=True)
class AimPoint:
    x_m: float
    y_m: float
    lat_deg: float
    lon_deg: float
    ecef: np.ndarray
    up_ecef: np.ndarray
    east_ecef: np.ndarray


@dataclass(frozen=True)
class CandidateShot:
    index: int
    t_mid: float
    t_start: float
    hold_start: float
    hold_end: float
    q_bn: np.ndarray
    clip_area_m2: float
    fine_bits: int
    fine_cells: int
    off_nadir_deg: float
    active_time_s: float
    slew_from_prev_deg: float
    aim_lat_deg: float
    aim_lon_deg: float


@dataclass(frozen=True)
class GeometrySummary:
    closest_index: int
    face_direction_xy: np.ndarray
    centroid_min_off_deg: float
    corner_min_off_deg: float
    guard_min_off_deg: float
    frame_min_off_deg: float
    mode: str


@dataclass(frozen=True)
class BeamState:
    selected_ids: Tuple[int, ...]
    used_bits: int
    covered_bits: int
    covered_cells: int
    exact_area_sum_m2: float
    active_time_s: float
    slew_deg_sum: float
    end_time: float
    last_id: int
    last_q: np.ndarray


class LocalProjection:
    def __init__(self, lat0_deg: float, lon0_deg: float):
        self.lat0_rad = math.radians(lat0_deg)
        self.lon0_rad = math.radians(lon0_deg)
        self.cos0 = math.cos(self.lat0_rad)
        self.radius = WGS84_A

    def to_xy(self, lat_deg: float, lon_deg: float) -> Tuple[float, float]:
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        x = (lon - self.lon0_rad) * self.cos0 * self.radius
        y = (lat - self.lat0_rad) * self.radius
        return float(x), float(y)

    def to_llh(self, x_m: float, y_m: float) -> Tuple[float, float]:
        lat = self.lat0_rad + y_m / self.radius
        lon = self.lon0_rad + x_m / max(self.cos0 * self.radius, 1e-12)
        return math.degrees(lat), math.degrees(lon)


def plan_imaging(
    tle_line1: str,
    tle_line2: str,
    aoi_polygon_llh: List[Tuple[float, float]],
    pass_start_utc: str,
    pass_end_utc: str,
    sc_params: Dict[str, Any],
) -> Dict[str, Any]:
    integration_s = float(sc_params["integration_s"])
    fov_deg = tuple(float(v) for v in sc_params["fov_deg"])
    pass_start = _parse_iso_utc(pass_start_utc)
    pass_end = _parse_iso_utc(pass_end_utc)
    pass_duration_s = max((pass_end - pass_start).total_seconds(), 0.0)

    vertices_llh = _strip_closed_polygon(aoi_polygon_llh)
    if len(vertices_llh) < 3 or pass_duration_s <= 0.0:
        return _identity_schedule(pass_duration_s, "degenerate input geometry or pass duration")

    centroid_lat = sum(p[0] for p in vertices_llh) / len(vertices_llh)
    centroid_lon = sum(p[1] for p in vertices_llh) / len(vertices_llh)
    projection = LocalProjection(centroid_lat, centroid_lon)
    aoi_xy = np.array([projection.to_xy(lat, lon) for lat, lon in vertices_llh], dtype=float)
    if abs(_polygon_area_signed(aoi_xy)) < 1e-6:
        return _identity_schedule(pass_duration_s, "degenerate AOI polygon")
    if _polygon_area_signed(aoi_xy) < 0.0:
        aoi_xy = aoi_xy[::-1].copy()

    aoi_area_m2 = abs(_polygon_area_signed(aoi_xy))
    centroid_ecef = _llh_to_ecef(centroid_lat, centroid_lon, 0.0)

    sat = Satrec.twoline2rv(tle_line1, tle_line2)
    states = _propagate_states(sat, pass_start, pass_duration_s, PROP_DT_S, projection)
    if not states:
        return _identity_schedule(pass_duration_s, "SGP4 propagation failed")

    geometry = _classify_pass_geometry(states, centroid_ecef, aoi_xy, projection, fov_deg)
    fine_grid_xy, inside_mask = _build_fine_grid(aoi_xy, FINE_GRID_NX, FINE_GRID_NY)
    if len(fine_grid_xy) == 0 or int(np.count_nonzero(inside_mask)) == 0:
        return _identity_schedule(pass_duration_s, "No fine-grid cells inside AOI")

    fine_grid_area_m2 = aoi_area_m2 / max(len(fine_grid_xy), 1)

    frame_bins = _estimate_frame_bins(states, aoi_xy, projection, centroid_ecef, fov_deg, geometry.face_direction_xy)
    candidates: List[CandidateShot] = []
    edge_notes = ""

    if geometry.mode == "edge_only":
        candidates, edge_notes = _edge_only_search(
            states=states,
            closest_index=geometry.closest_index,
            face_direction_xy=geometry.face_direction_xy,
            aoi_xy=aoi_xy,
            projection=projection,
            fine_grid_xy=fine_grid_xy,
            fine_grid_area_m2=fine_grid_area_m2,
            fov_deg=fov_deg,
            integration_s=integration_s,
            pass_duration_s=pass_duration_s,
        )
        if not candidates:
            notes = (
                "Exact edge-only search found no valid AOI-intersecting footprint under the 60 deg gate; "
                f"min centroid off-nadir={geometry.centroid_min_off_deg:.2f} deg, "
                f"min corner off-nadir={geometry.corner_min_off_deg:.2f} deg, "
                f"min guard off-nadir={geometry.guard_min_off_deg:.2f} deg"
            )
            return {
                "objective": "max_score_case_adaptive_mosaic",
                "attitude": _build_identity_attitude(pass_duration_s),
                "shutter": [],
                "notes": notes,
                "target_hints_llh": [],
            }
    else:
        spacing_bin = _choose_spacing_bin(frame_bins, geometry.frame_min_off_deg)
        aim_points = _build_mosaic_lattice(aoi_xy, projection, spacing_bin)
        aim_points = _inject_edge_aim_points(
            aim_points=aim_points,
            states=states,
            closest_index=geometry.closest_index,
            aoi_xy=aoi_xy,
            projection=projection,
            fine_grid_xy=fine_grid_xy,
            fine_grid_area_m2=fine_grid_area_m2,
            fov_deg=fov_deg,
            integration_s=integration_s,
            pass_duration_s=pass_duration_s,
            frame_dims=spacing_bin,
        )
        if not aim_points:
            return _identity_schedule(pass_duration_s, "No candidate aim points generated")
        dynamic_max_off = min(59.5, max(57.5, geometry.centroid_min_off_deg + 2.0))
        candidates = _generate_lattice_candidates(
            states=states,
            aim_points=aim_points,
            aoi_xy=aoi_xy,
            projection=projection,
            fine_grid_xy=fine_grid_xy,
            fine_grid_area_m2=fine_grid_area_m2,
            fov_deg=fov_deg,
            mode=geometry.mode,
            integration_s=integration_s,
            pass_duration_s=pass_duration_s,
            max_off_nadir_deg=dynamic_max_off,
        )
        if len(candidates) > DIRECT_CANDIDATE_FALLBACK_LIMIT:
            aim_points = _build_mosaic_lattice(
                aoi_xy,
                projection,
                spacing_bin,
                spacing_factor=MOSAIC_FALLBACK_SPACING_FACTOR,
            )
            aim_points = _inject_edge_aim_points(
                aim_points=aim_points,
                states=states,
                closest_index=geometry.closest_index,
                aoi_xy=aoi_xy,
                projection=projection,
                fine_grid_xy=fine_grid_xy,
                fine_grid_area_m2=fine_grid_area_m2,
                fov_deg=fov_deg,
                integration_s=integration_s,
                pass_duration_s=pass_duration_s,
                frame_dims=spacing_bin,
            )
            candidates = _generate_lattice_candidates(
                states=states,
                aim_points=aim_points,
                aoi_xy=aoi_xy,
                projection=projection,
                fine_grid_xy=fine_grid_xy,
                fine_grid_area_m2=fine_grid_area_m2,
                fov_deg=fov_deg,
                mode=geometry.mode,
                integration_s=integration_s,
                pass_duration_s=pass_duration_s,
                max_off_nadir_deg=dynamic_max_off,
            )
            edge_notes = f"fallback_spacing={MOSAIC_FALLBACK_SPACING_FACTOR:.2f}"

    if not candidates:
        notes = (
            "Planner produced no valid candidates; "
            f"mode={geometry.mode}, min centroid off-nadir={geometry.centroid_min_off_deg:.2f} deg, "
            f"min corner off-nadir={geometry.corner_min_off_deg:.2f} deg"
        )
        return {
            "objective": "max_score_case_adaptive_mosaic",
            "attitude": _build_identity_attitude(pass_duration_s),
            "shutter": [],
            "notes": notes,
            "target_hints_llh": [],
        }

    candidates.sort(key=lambda shot: (shot.t_mid, -shot.clip_area_m2, shot.off_nadir_deg))
    compat_start, compat_pair = _build_compatibility(candidates)
    selected = _beam_select(candidates, compat_start, compat_pair)
    selected = _refine_insert(candidates, selected, compat_start, compat_pair)
    selected = _refine_swap(candidates, selected, compat_start, compat_pair)
    selected = _refine_drop(selected, compat_start, compat_pair)
    selected = _refine_compact(candidates, selected)

    attitude = _synthesize_attitude(selected, integration_s, pass_duration_s)
    shutter = [
        {"t_start": round(float(shot.t_start), 6), "duration": float(integration_s)}
        for shot in selected
    ]
    target_hints = [
        {"lat_deg": float(shot.aim_lat_deg), "lon_deg": float(shot.aim_lon_deg)}
        for shot in selected
    ]

    covered_bits = 0
    covered_area_sum = 0.0
    for shot in selected:
        covered_bits |= shot.fine_bits
        covered_area_sum += shot.clip_area_m2
    approx_cov = covered_bits.bit_count() / max(len(fine_grid_xy), 1)
    notes = (
        "Score-first case-adaptive mosaic; "
        f"mode={geometry.mode}, closest_idx={geometry.closest_index}, "
        f"min centroid off-nadir={geometry.centroid_min_off_deg:.2f} deg, "
        f"min corner off-nadir={geometry.corner_min_off_deg:.2f} deg, "
        f"min guard off-nadir={geometry.guard_min_off_deg:.2f} deg, "
        f"candidates={len(candidates)}, selected={len(selected)}, fine_coverage~={approx_cov:.3f}"
    )
    if edge_notes:
        notes += f"; {edge_notes}"

    return {
        "objective": "max_score_case_adaptive_mosaic",
        "attitude": attitude,
        "shutter": shutter,
        "notes": notes,
        "target_hints_llh": target_hints,
    }


def _identity_schedule(pass_duration_s: float, note: str) -> Dict[str, Any]:
    return {
        "objective": "max_score_case_adaptive_mosaic",
        "attitude": _build_identity_attitude(pass_duration_s),
        "shutter": [],
        "notes": note,
        "target_hints_llh": [],
    }


def _build_identity_attitude(pass_duration_s: float) -> List[Dict[str, Any]]:
    samples: List[Tuple[float, np.ndarray]] = []
    t = 0.0
    while t < pass_duration_s - EPS:
        samples.append((t, IDENTITY_QUAT.copy()))
        t += HOLD_SAMPLE_DT_S
    samples.append((pass_duration_s, IDENTITY_QUAT.copy()))
    return _finalize_attitude(samples)


def _parse_iso_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def _strip_closed_polygon(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(points) >= 2 and points[0] == points[-1]:
        return list(points[:-1])
    return list(points)


def _gmst_rad(dt: datetime) -> float:
    jd, fr = jday(
        dt.year,
        dt.month,
        dt.day,
        dt.hour,
        dt.minute,
        dt.second + dt.microsecond * 1e-6,
    )
    t_cent = ((jd - 2451545.0) + fr) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_cent
        + 0.093104 * t_cent * t_cent
        - 6.2e-6 * t_cent * t_cent * t_cent
    )
    gmst_sec %= 86400.0
    if gmst_sec < 0.0:
        gmst_sec += 86400.0
    return (gmst_sec / 240.0) * math.pi / 180.0


def _rotz(theta: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _llh_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt_m) * cos_lat * cos_lon
    y = (n + alt_m) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=float)


def _ecef_to_llh(r_ecef: np.ndarray) -> Tuple[float, float, float]:
    x = float(r_ecef[0])
    y = float(r_ecef[1])
    z = float(r_ecef[2])
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-3:
        lat = math.copysign(math.pi / 2.0, z)
        alt = abs(z) - WGS84_B
        return lat, lon, alt
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        sin_lat = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        alt = p / max(math.cos(lat), 1e-12) - n
        lat_new = math.atan2(z, p * (1.0 - WGS84_E2 * n / max(n + alt, 1e-12)))
        if abs(lat_new - lat) < 1e-12:
            lat = lat_new
            break
        lat = lat_new
    sin_lat = math.sin(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    alt = p / max(math.cos(lat), 1e-12) - n
    return lat, lon, alt


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return v.copy()
    return v / norm


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    return _normalize(np.asarray(q, dtype=float))


def _quat_to_rot_bn(q: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = _quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )


def _rot_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=float)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    return _quat_normalize(np.array([qx, qy, qz, qw], dtype=float))


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    qa = _quat_normalize(q0)
    qb = _quat_normalize(q1)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        return _quat_normalize(qa + u * (qb - qa))
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta_0 * u
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return s0 * qa + s1 * qb


def _quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> float:
    dot = abs(float(np.dot(_quat_normalize(q0), _quat_normalize(q1))))
    dot = max(-1.0, min(1.0, dot))
    return 2.0 * math.acos(dot)


def _propagate_states(
    sat: Satrec, pass_start: datetime, pass_duration_s: float, dt_s: float, projection: LocalProjection
) -> List[OrbitState]:
    n_steps = int(math.floor(pass_duration_s / dt_s)) + 1
    states: List[OrbitState] = []
    for i in range(n_steps):
        t = min(i * dt_s, pass_duration_s)
        when = pass_start + timedelta(seconds=t)
        jd, fr = jday(
            when.year,
            when.month,
            when.day,
            when.hour,
            when.minute,
            when.second + when.microsecond * 1e-6,
        )
        err, r_km, v_kmps = sat.sgp4(jd, fr)
        if err != 0:
            raise RuntimeError(f"SGP4 failed: {SGP4_ERRORS.get(err, err)}")
        r_eci = np.asarray(r_km, dtype=float) * 1000.0
        v_eci = np.asarray(v_kmps, dtype=float) * 1000.0
        gmst = _gmst_rad(when)
        rot_eci_to_ecef = _rotz(-gmst)
        rot_ecef_to_eci = _rotz(gmst)
        r_ecef = rot_eci_to_ecef @ r_eci
        lat_rad, lon_rad, _ = _ecef_to_llh(r_ecef)
        subsat_xy = np.array(projection.to_xy(math.degrees(lat_rad), math.degrees(lon_rad)), dtype=float)
        states.append(
            OrbitState(
                t=float(t),
                utc=when,
                r_eci=r_eci,
                v_eci=v_eci,
                r_ecef=r_ecef,
                gmst_rad=gmst,
                rot_ecef_to_eci=rot_ecef_to_eci,
                rot_eci_to_ecef=rot_eci_to_ecef,
                subsat_xy=subsat_xy,
            )
        )
    return states


def _classify_pass_geometry(
    states: Sequence[OrbitState],
    centroid_ecef: np.ndarray,
    aoi_xy: np.ndarray,
    projection: LocalProjection,
    fov_deg: Tuple[float, float],
) -> GeometrySummary:
    bbox = _polygon_bounds(aoi_xy)
    corners_xy = np.array(
        [
            [bbox[0], bbox[2]],
            [bbox[1], bbox[2]],
            [bbox[1], bbox[3]],
            [bbox[0], bbox[3]],
        ],
        dtype=float,
    )
    corners_ecef = [_llh_to_ecef(*projection.to_llh(float(x), float(y)), 0.0) for x, y in corners_xy]

    closest_index = 0
    closest_ground = float("inf")
    face_direction_xy = np.array([1.0, 0.0], dtype=float)
    centroid_min_off = float("inf")
    corner_min_off = float("inf")
    for idx, state in enumerate(states):
        centroid_min_off = min(centroid_min_off, _off_nadir_deg(state.r_ecef, centroid_ecef, centroid_ecef))
        for corner_ecef in corners_ecef:
            corner_min_off = min(corner_min_off, _off_nadir_deg(state.r_ecef, corner_ecef, corner_ecef))
        ground_dist = float(np.linalg.norm(state.subsat_xy))
        if ground_dist < closest_ground:
            closest_ground = ground_dist
            closest_index = idx
            if ground_dist > 1e-6:
                face_direction_xy = state.subsat_xy / ground_dist

    frame_half = _nominal_half_frame_m(states[closest_index], fov_deg)
    guard_points_xy = _build_guard_ring_points(aoi_xy, face_direction_xy, frame_half)
    guard_min_off = float("inf")
    frame_min_off = float("inf")
    for x, y in guard_points_xy:
        lat, lon = projection.to_llh(float(x), float(y))
        ecef = _llh_to_ecef(lat, lon, 0.0)
        local_min = min(_off_nadir_deg(state.r_ecef, ecef, ecef) for state in states)
        guard_min_off = min(guard_min_off, local_min)
        if _point_in_polygon(x, y, aoi_xy):
            frame_min_off = min(frame_min_off, local_min)

    if frame_min_off == float("inf"):
        frame_min_off = min(centroid_min_off, corner_min_off)

    if min(centroid_min_off, corner_min_off) > 60.0:
        mode = "edge_only"
    elif min(frame_min_off, guard_min_off) < DIRECT_POINTING_MAX_DEG:
        mode = "direct" if centroid_min_off < 20.0 else "oblique"
    else:
        mode = "oblique"

    return GeometrySummary(
        closest_index=closest_index,
        face_direction_xy=_normalize(face_direction_xy),
        centroid_min_off_deg=float(centroid_min_off),
        corner_min_off_deg=float(corner_min_off),
        guard_min_off_deg=float(guard_min_off),
        frame_min_off_deg=float(frame_min_off),
        mode=mode,
    )


def _build_guard_ring_points(aoi_xy: np.ndarray, face_direction_xy: np.ndarray, frame_half_m: float) -> np.ndarray:
    xmin, xmax, ymin, ymax = _polygon_bounds(aoi_xy)
    pad = max(frame_half_m, 12000.0)
    pts = [
        (xmin - pad, ymin - pad),
        (xmax + pad, ymin - pad),
        (xmax + pad, ymax + pad),
        (xmin - pad, ymax + pad),
        (xmin - pad, 0.5 * (ymin + ymax)),
        (xmax + pad, 0.5 * (ymin + ymax)),
        (0.5 * (xmin + xmax), ymin - pad),
        (0.5 * (xmin + xmax), ymax + pad),
    ]
    fx = float(face_direction_xy[0])
    fy = float(face_direction_xy[1])
    side_x = xmax + pad if fx >= 0.0 else xmin - pad
    side_y = ymax + pad if fy >= 0.0 else ymin - pad
    pts.extend(
        [
            (side_x, ymin - pad),
            (side_x, ymax + pad),
            (xmin - pad, side_y),
            (xmax + pad, side_y),
        ]
    )
    return np.array(pts, dtype=float)


def _build_fine_grid(aoi_xy: np.ndarray, nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray]:
    xmin, xmax, ymin, ymax = _polygon_bounds(aoi_xy)
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    pts: List[Tuple[float, float]] = []
    inside_flags: List[bool] = []
    for iy in range(ny):
        y = ymin + (iy + 0.5) * dy
        for ix in range(nx):
            x = xmin + (ix + 0.5) * dx
            inside = _point_in_polygon(x, y, aoi_xy)
            if inside:
                pts.append((x, y))
            inside_flags.append(inside)
    return np.array(pts, dtype=float), np.array(inside_flags, dtype=bool)


def _estimate_frame_bins(
    states: Sequence[OrbitState],
    aoi_xy: np.ndarray,
    projection: LocalProjection,
    centroid_ecef: np.ndarray,
    fov_deg: Tuple[float, float],
    face_direction_xy: np.ndarray,
) -> Dict[str, Tuple[float, float]]:
    bbox = _polygon_bounds(aoi_xy)
    center_xy = np.array([(bbox[0] + bbox[1]) * 0.5, (bbox[2] + bbox[3]) * 0.5], dtype=float)
    side_xy = center_xy + _normalize(face_direction_xy) * 0.5 * max(bbox[1] - bbox[0], bbox[3] - bbox[2])
    refs_xy = [
        center_xy,
        np.array([bbox[0], center_xy[1]], dtype=float),
        np.array([bbox[1], center_xy[1]], dtype=float),
        np.array([center_xy[0], bbox[2]], dtype=float),
        np.array([center_xy[0], bbox[3]], dtype=float),
        side_xy,
    ]
    bins: Dict[str, Tuple[float, float]] = {}
    bin_specs = [("0_20", 0.0, 20.0), ("20_40", 20.0, 40.0), ("40_60", 40.0, 60.0)]
    for name, lo, hi in bin_specs:
        best_dims = None
        best_gap = float("inf")
        mid = 0.5 * (lo + hi)
        for ref_xy in refs_xy:
            lat, lon = projection.to_llh(float(ref_xy[0]), float(ref_xy[1]))
            ref_ecef = _llh_to_ecef(lat, lon, 0.0)
            east = _local_east_ecef(lon)
            for state in states:
                off = _off_nadir_deg(state.r_ecef, ref_ecef, ref_ecef)
                if off < lo - 0.5 or off > hi + 0.5 or off > 59.5:
                    continue
                q = _make_stare_quaternion(state, ref_ecef, east, 0.0)
                corners = _project_footprint_xy(q, state, projection, _build_corner_dirs(fov_deg))
                if corners is None:
                    continue
                dims = _polygon_extents(corners)
                gap = abs(off - mid)
                if gap < best_gap:
                    best_gap = gap
                    best_dims = dims
        if best_dims is None:
            nominal = _nominal_half_frame_m(states[min(len(states) // 2, len(states) - 1)], fov_deg)
            scale = 1.0 / max(math.cos(math.radians(mid)), 0.35)
            best_dims = (2.0 * nominal * scale, 2.0 * nominal * scale)
        bins[name] = best_dims
    return bins


def _choose_spacing_bin(frame_bins: Dict[str, Tuple[float, float]], frame_min_off_deg: float) -> Tuple[float, float]:
    if frame_min_off_deg < 20.0:
        return frame_bins["0_20"]
    if frame_min_off_deg < 40.0:
        return (
            min(frame_bins["0_20"][0], frame_bins["20_40"][0]),
            min(frame_bins["0_20"][1], frame_bins["20_40"][1]),
        )
    return (
        min(frame_bins["0_20"][0], frame_bins["20_40"][0], frame_bins["40_60"][0]),
        min(frame_bins["0_20"][1], frame_bins["20_40"][1], frame_bins["40_60"][1]),
    )


def _quantized_aim_key(x_m: float, y_m: float) -> Tuple[int, int]:
    return (int(round(x_m / 250.0)), int(round(y_m / 250.0)))


def _make_aim_point(x_m: float, y_m: float, projection: LocalProjection) -> AimPoint:
    lat, lon = projection.to_llh(float(x_m), float(y_m))
    ecef = _llh_to_ecef(lat, lon, 0.0)
    return AimPoint(
        x_m=float(x_m),
        y_m=float(y_m),
        lat_deg=float(lat),
        lon_deg=float(lon),
        ecef=ecef,
        up_ecef=_normalize(ecef),
        east_ecef=_local_east_ecef(lon),
    )


def _build_mosaic_lattice(
    aoi_xy: np.ndarray,
    projection: LocalProjection,
    frame_dims: Tuple[float, float],
    spacing_factor: float = MOSAIC_SPACING_FACTOR,
) -> List[AimPoint]:
    frame_w = max(frame_dims[0], 12000.0)
    frame_h = max(frame_dims[1], 12000.0)
    dx = max(spacing_factor * frame_w, 8000.0)
    dy = max(spacing_factor * frame_h, 8000.0)
    xmin, xmax, ymin, ymax = _polygon_bounds(aoi_xy)
    xmin -= frame_w
    xmax += frame_w
    ymin -= frame_h
    ymax += frame_h
    offsets = ((0.0, 0.0), (0.5 * dx, 0.5 * dy))
    points: Dict[Tuple[int, int], AimPoint] = {}
    for ox, oy in offsets:
        y = ymin + oy
        while y <= ymax + EPS:
            x = xmin + ox
            while x <= xmax + EPS:
                key = _quantized_aim_key(x, y)
                points[key] = _make_aim_point(x, y, projection)
                x += dx
            y += dy
    return sorted(points.values(), key=lambda p: (p.y_m, p.x_m))


def _edge_axis_values(vmin: float, vmax: float, inset: float, step: float) -> List[float]:
    start = vmin + inset
    end = vmax - inset
    if start > end:
        return [0.5 * (vmin + vmax)]
    values: List[float] = []
    v = start
    while v <= end + EPS:
        values.append(float(v))
        v += step
    if values and end - values[-1] > 250.0:
        values.append(float(end))
    return values


def _inject_edge_aim_points(
    aim_points: Sequence[AimPoint],
    states: Sequence[OrbitState],
    closest_index: int,
    aoi_xy: np.ndarray,
    projection: LocalProjection,
    fine_grid_xy: np.ndarray,
    fine_grid_area_m2: float,
    fov_deg: Tuple[float, float],
    integration_s: float,
    pass_duration_s: float,
    frame_dims: Tuple[float, float],
) -> List[AimPoint]:
    if not states:
        return list(aim_points)

    frame_w = max(frame_dims[0], 12000.0)
    frame_h = max(frame_dims[1], 12000.0)
    xmin, xmax, ymin, ymax = _polygon_bounds(aoi_xy)

    x_vals = _edge_axis_values(xmin, xmax, 0.5 * frame_w, 0.5 * frame_w)
    y_vals = _edge_axis_values(ymin, ymax, 0.5 * frame_h, 0.5 * frame_h)
    bottom_y = ymin + 0.5 * frame_h
    top_y = ymax - 0.5 * frame_h
    left_x = xmin + 0.5 * frame_w
    right_x = xmax - 0.5 * frame_w

    edge_xy: List[Tuple[float, float]] = []
    for x in x_vals:
        edge_xy.append((x, bottom_y))
        edge_xy.append((x, top_y))
    for y in y_vals:
        edge_xy.append((left_x, y))
        edge_xy.append((right_x, y))

    points: Dict[Tuple[int, int], AimPoint] = {
        _quantized_aim_key(point.x_m, point.y_m): point for point in aim_points
    }
    eval_state = states[max(0, min(closest_index, len(states) - 1))]
    corner_dirs_b = _build_corner_dirs(fov_deg)

    for x, y in edge_xy:
        key = _quantized_aim_key(x, y)
        if key in points:
            continue
        aim = _make_aim_point(x, y, projection)
        shot = _evaluate_candidate(
            index=-1,
            state=eval_state,
            aim=aim,
            aoi_xy=aoi_xy,
            projection=projection,
            fine_grid_xy=fine_grid_xy,
            fine_grid_area_m2=fine_grid_area_m2,
            corner_dirs_b=corner_dirs_b,
            integration_s=integration_s,
            pass_duration_s=pass_duration_s,
            max_off_nadir_deg=DIRECT_POINTING_MAX_DEG,
            area_floor=MIN_DIRECT_CLIP_AREA_M2,
        )
        if shot is not None:
            points[key] = aim

    return sorted(points.values(), key=lambda p: (p.y_m, p.x_m))


def _generate_lattice_candidates(
    states: Sequence[OrbitState],
    aim_points: Sequence[AimPoint],
    aoi_xy: np.ndarray,
    projection: LocalProjection,
    fine_grid_xy: np.ndarray,
    fine_grid_area_m2: float,
    fov_deg: Tuple[float, float],
    mode: str,
    integration_s: float,
    pass_duration_s: float,
    max_off_nadir_deg: float,
) -> List[CandidateShot]:
    candidates: List[CandidateShot] = []
    index = 0
    area_floor = MIN_DIRECT_CLIP_AREA_M2 if mode != "edge_only" else MIN_EDGE_CLIP_AREA_M2
    corner_dirs_b = _build_corner_dirs(fov_deg)
    state_r_ecef = np.stack([state.r_ecef for state in states], axis=0)
    for aim in aim_points:
        off_deg = _off_nadir_series_deg(state_r_ecef, aim.ecef)
        eval_indices = _pick_eval_indices(off_deg, max_off_nadir_deg)
        if not eval_indices:
            continue
        local_best: List[CandidateShot] = []
        for idx in eval_indices:
            state = states[idx]
            shot = _evaluate_candidate(
                index=index,
                state=state,
                aim=aim,
                aoi_xy=aoi_xy,
                projection=projection,
                fine_grid_xy=fine_grid_xy,
                fine_grid_area_m2=fine_grid_area_m2,
                corner_dirs_b=corner_dirs_b,
                integration_s=integration_s,
                pass_duration_s=pass_duration_s,
                max_off_nadir_deg=max_off_nadir_deg,
                area_floor=area_floor,
            )
            if shot is None:
                continue
            local_best = _push_best_local_shots(local_best, shot, MAX_CENTER_CANDIDATES)
            index += 1
        candidates.extend(local_best)
    return candidates


def _push_best_local_shots(
    current: List[CandidateShot], shot: CandidateShot, limit: int
) -> List[CandidateShot]:
    shots = list(current)
    shots.append(shot)
    if len(shots) <= limit:
        return shots

    # Diversified selection: keep shots by multiple criteria
    # 1. Best clip_area (top 2)
    by_area = sorted(shots, key=lambda s: (s.clip_area_m2, s.fine_cells), reverse=True)
    # 2. Lowest off_nadir (top 2)
    by_nadir = sorted(shots, key=lambda s: s.off_nadir_deg)
    # 3. Earliest time (top 2)
    by_early = sorted(shots, key=lambda s: s.t_mid)
    # 4. Latest time (top 2)
    by_late = sorted(shots, key=lambda s: -s.t_mid)

    kept: List[CandidateShot] = []
    seen_tmid = set()

    def _try_add(cand: CandidateShot) -> bool:
        # Deduplicate by t_mid proximity
        tmid_key = round(cand.t_mid * 2.0)
        if tmid_key in seen_tmid:
            return False
        seen_tmid.add(tmid_key)
        kept.append(cand)
        return True

    per_bucket = max(1, limit // 4)
    for bucket in [by_area, by_nadir, by_early, by_late]:
        added = 0
        for cand in bucket:
            if len(kept) >= limit:
                break
            if _try_add(cand):
                added += 1
                if added >= per_bucket:
                    break

    # Fill remaining slots with best-area shots not yet added
    if len(kept) < limit:
        for cand in by_area:
            if len(kept) >= limit:
                break
            _try_add(cand)

    return kept


def _evaluate_candidate(
    index: int,
    state: OrbitState,
    aim: AimPoint,
    aoi_xy: np.ndarray,
    projection: LocalProjection,
    fine_grid_xy: np.ndarray,
    fine_grid_area_m2: float,
    corner_dirs_b: np.ndarray,
    integration_s: float,
    pass_duration_s: float,
    max_off_nadir_deg: float,
    area_floor: float,
) -> CandidateShot | None:
    t_mid = state.t
    t_start = t_mid - 0.5 * integration_s

    off_nadir_deg = _off_nadir_deg(state.r_ecef, aim.ecef, aim.ecef)
    if off_nadir_deg > max_off_nadir_deg:
        return None

    # Adaptive hold_pad: small for near-nadir, larger for oblique
    hold_pad_s = max(0.10, min(0.20, off_nadir_deg * 0.008))

    hold_start = t_start - hold_pad_s
    hold_end = t_start + integration_s + hold_pad_s
    if hold_start < -EPS or hold_end > pass_duration_s + EPS:
        return None

    los_ecef = aim.ecef - state.r_ecef
    los_norm = float(np.linalg.norm(los_ecef))
    if los_norm < 1e-6:
        return None
    los_hat_eci = state.rot_ecef_to_eci @ (los_ecef / los_norm)

    base_axis_eci = state.rot_ecef_to_eci @ aim.east_ecef
    base_axis_eci = base_axis_eci - float(np.dot(base_axis_eci, los_hat_eci)) * los_hat_eci
    if float(np.linalg.norm(base_axis_eci)) < 1e-8:
        base_axis_eci = state.v_eci - float(np.dot(state.v_eci, los_hat_eci)) * los_hat_eci
    if float(np.linalg.norm(base_axis_eci)) < 1e-8:
        return None

    coarse_rolls = tuple(np.arange(0.0, 180.0, ROLL_COARSE_STEP_DEG))
    best = _search_best_roll(
        state=state,
        projection=projection,
        aoi_xy=aoi_xy,
        fine_grid_xy=fine_grid_xy,
        fine_grid_area_m2=fine_grid_area_m2,
        corner_dirs_b=corner_dirs_b,
        los_hat_eci=los_hat_eci,
        base_axis_eci=base_axis_eci,
        coarse_rolls=coarse_rolls,
    )
    if best is None or best[0] < area_floor:
        return None

    best_area, best_q, _, best_corners = best
    mask = _points_in_convex_quad(best_corners, fine_grid_xy)
    best_bits = _mask_to_bitset(mask)
    best_cells = int(mask.sum())
    if best_cells <= 0:
        return None
    return CandidateShot(
        index=index,
        t_mid=float(t_mid),
        t_start=float(t_start),
        hold_start=float(hold_start),
        hold_end=float(hold_end),
        q_bn=best_q,
        clip_area_m2=float(best_area),
        fine_bits=int(best_bits),
        fine_cells=int(best_cells),
        off_nadir_deg=float(off_nadir_deg),
        active_time_s=float(hold_end - hold_start),
        slew_from_prev_deg=0.0,
        aim_lat_deg=float(aim.lat_deg),
        aim_lon_deg=float(aim.lon_deg),
    )


def _search_best_roll(
    state: OrbitState,
    projection: LocalProjection,
    aoi_xy: np.ndarray,
    fine_grid_xy: np.ndarray,
    fine_grid_area_m2: float,
    corner_dirs_b: np.ndarray,
    los_hat_eci: np.ndarray,
    base_axis_eci: np.ndarray,
    coarse_rolls: Iterable[float],
) -> Tuple[float, np.ndarray, float, np.ndarray] | None:
    u_axis = _normalize(base_axis_eci)
    v_axis = _normalize(np.cross(los_hat_eci, u_axis))
    if float(np.linalg.norm(v_axis)) < 1e-8:
        return None

    best_roll = None
    best_summary = None
    for roll_deg in coarse_rolls:
        summary = _evaluate_roll(
            roll_deg,
            state,
            projection,
            aoi_xy,
            fine_grid_xy,
            fine_grid_area_m2,
            corner_dirs_b,
            los_hat_eci,
            u_axis,
            v_axis,
        )
        if summary is None:
            continue
        if best_summary is None or summary[0] > best_summary[0] + 1e-6:
            best_roll = roll_deg
            best_summary = summary
    if best_roll is None or best_summary is None:
        return None

    refined_rolls = []
    for delta in ROLL_REFINE_DEG:
        refined_rolls.append((best_roll + delta) % 180.0)
    for roll_deg in refined_rolls:
        summary = _evaluate_roll(
            roll_deg,
            state,
            projection,
            aoi_xy,
            fine_grid_xy,
            fine_grid_area_m2,
            corner_dirs_b,
            los_hat_eci,
            u_axis,
            v_axis,
        )
        if summary is None:
            continue
        if best_summary is None or summary[0] > best_summary[0] + 1e-6:
            best_summary = summary
    return best_summary


def _evaluate_roll(
    roll_deg: float,
    state: OrbitState,
    projection: LocalProjection,
    aoi_xy: np.ndarray,
    fine_grid_xy: np.ndarray,
    fine_grid_area_m2: float,
    corner_dirs_b: np.ndarray,
    los_hat_eci: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
) -> Tuple[float, np.ndarray, float, np.ndarray] | None:
    roll_rad = math.radians(roll_deg)
    x_axis = _normalize(math.cos(roll_rad) * u_axis + math.sin(roll_rad) * v_axis)
    y_axis = _normalize(np.cross(los_hat_eci, x_axis))
    if float(np.linalg.norm(y_axis)) < 1e-8:
        return None
    q_bn = _rot_to_quat_xyzw(np.column_stack([x_axis, y_axis, los_hat_eci]))
    corners_xy = _project_footprint_xy(q_bn, state, projection, corner_dirs_b)
    if corners_xy is None:
        return None
    clipped = _clip_convex_polygon(corners_xy, aoi_xy)
    if clipped.size == 0:
        return None
    clip_area = abs(_polygon_area_signed(clipped))
    if clip_area <= 0.0:
        return None
    return clip_area, q_bn, roll_deg, corners_xy


def _edge_only_search(
    states: Sequence[OrbitState],
    closest_index: int,
    face_direction_xy: np.ndarray,
    aoi_xy: np.ndarray,
    projection: LocalProjection,
    fine_grid_xy: np.ndarray,
    fine_grid_area_m2: float,
    fov_deg: Tuple[float, float],
    integration_s: float,
    pass_duration_s: float,
) -> Tuple[List[CandidateShot], str]:
    start_t = max(0.0, states[closest_index].t - EDGE_SEARCH_HALF_WINDOW_S)
    end_t = min(states[-1].t, states[closest_index].t + EDGE_SEARCH_HALF_WINDOW_S)
    start_idx = max(0, int(round(start_t / PROP_DT_S)))
    end_idx = min(len(states) - 1, int(round(end_t / PROP_DT_S)))
    search_states = states[start_idx : end_idx + 1]

    direction = _normalize(face_direction_xy)
    if float(np.linalg.norm(direction)) < 1e-8:
        direction = np.array([1.0, 0.0], dtype=float)
    normal = np.array([-direction[1], direction[0]], dtype=float)

    uv = np.stack([aoi_xy @ direction, aoi_xy @ normal], axis=1)
    umin = float(np.min(uv[:, 0]))
    umax = float(np.max(uv[:, 0]))
    vmin = float(np.min(uv[:, 1]))
    vmax = float(np.max(uv[:, 1]))

    u_vals = np.arange(umax, umax + EDGE_OUTWARD_GUARD_M + EDGE_GRID_STEP_M, EDGE_GRID_STEP_M)
    v_vals = np.arange(vmin - EDGE_CROSS_GUARD_M, vmax + EDGE_CROSS_GUARD_M + EDGE_GRID_STEP_M, EDGE_GRID_STEP_M)

    xy_pts: List[Tuple[float, float]] = []
    for u in u_vals:
        for v in v_vals:
            pt = direction * u + normal * v
            xy_pts.append((float(pt[0]), float(pt[1])))
    xy_pts_arr = np.array(xy_pts, dtype=float)
    lls = [projection.to_llh(float(x), float(y)) for x, y in xy_pts_arr]
    ecef_pts = np.array([_llh_to_ecef(lat, lon, 0.0) for lat, lon in lls], dtype=float)
    point_dist_to_aoi = _distance_points_to_aoi(xy_pts_arr, aoi_xy)
    corner_dirs_b = _build_corner_dirs(fov_deg)

    best_candidates: List[CandidateShot] = []
    total_accessible = 0
    tested_points = 0
    next_index = 0
    for state in search_states:
        off_deg = _off_nadir_series_deg_to_points(state.r_ecef, ecef_pts)
        accessible_idx = np.flatnonzero(off_deg <= EDGE_POINTING_MAX_DEG)
        if accessible_idx.size == 0:
            continue
        total_accessible += int(accessible_idx.size)
        accessible_idx = accessible_idx[np.argsort(point_dist_to_aoi[accessible_idx])[:EDGE_MAX_POINTS_PER_TIME]]
        for idx in accessible_idx:
            tested_points += 1
            lat, lon = lls[int(idx)]
            aim = AimPoint(
                x_m=float(xy_pts_arr[int(idx), 0]),
                y_m=float(xy_pts_arr[int(idx), 1]),
                lat_deg=float(lat),
                lon_deg=float(lon),
                ecef=ecef_pts[int(idx)],
                up_ecef=_normalize(ecef_pts[int(idx)]),
                east_ecef=_local_east_ecef(lon),
            )
            shot = _evaluate_candidate(
                index=next_index,
                state=state,
                aim=aim,
                aoi_xy=aoi_xy,
                projection=projection,
                fine_grid_xy=fine_grid_xy,
                fine_grid_area_m2=fine_grid_area_m2,
                corner_dirs_b=corner_dirs_b,
                integration_s=integration_s,
                pass_duration_s=pass_duration_s,
                max_off_nadir_deg=EDGE_POINTING_MAX_DEG,
                area_floor=MIN_EDGE_CLIP_AREA_M2,
            )
            next_index += 1
            if shot is None:
                continue
            best_candidates = _push_best_local_shots(best_candidates, shot, 12)
    notes = (
        f"edge_search_states={len(search_states)}, grid_points={len(xy_pts_arr)}, "
        f"accessible_samples={total_accessible}, tested_exact={tested_points}"
    )
    return sorted(best_candidates, key=lambda s: (s.t_mid, -s.clip_area_m2)), notes


def _distance_points_to_aoi(points_xy: np.ndarray, aoi_xy: np.ndarray) -> np.ndarray:
    xmin, xmax, ymin, ymax = _polygon_bounds(aoi_xy)
    dx = np.maximum(np.maximum(xmin - points_xy[:, 0], 0.0), points_xy[:, 0] - xmax)
    dy = np.maximum(np.maximum(ymin - points_xy[:, 1], 0.0), points_xy[:, 1] - ymax)
    return np.hypot(dx, dy)


def _build_compatibility(candidates: Sequence[CandidateShot]) -> Tuple[np.ndarray, np.ndarray]:
    n = len(candidates)
    start_ok = np.zeros(n, dtype=bool)
    pair_ok = np.zeros((n, n), dtype=bool)
    for i, shot in enumerate(candidates):
        start_ok[i] = shot.hold_start + EPS >= _slew_time_s(IDENTITY_QUAT, shot.q_bn)
    for i, prev in enumerate(candidates):
        for j, nxt in enumerate(candidates):
            if nxt.t_mid <= prev.t_mid:
                continue
            pair_ok[i, j] = nxt.hold_start + EPS >= prev.hold_end + _slew_time_s(prev.q_bn, nxt.q_bn)
    return start_ok, pair_ok


def _beam_select(
    candidates: Sequence[CandidateShot], start_ok: np.ndarray, pair_ok: np.ndarray
) -> List[CandidateShot]:
    beams = [
        BeamState(
            selected_ids=(),
            used_bits=0,
            covered_bits=0,
            covered_cells=0,
            exact_area_sum_m2=0.0,
            active_time_s=0.0,
            slew_deg_sum=0.0,
            end_time=0.0,
            last_id=-1,
            last_q=IDENTITY_QUAT.copy(),
        )
    ]
    all_beams = list(beams)
    hold_starts = [shot.hold_start for shot in candidates]

    while beams:
        expanded: List[BeamState] = []
        for beam in beams:
            if beam.last_id < 0:
                scan_start = 0
            else:
                scan_start = bisect_left(hold_starts, beam.end_time - EPS, lo=beam.last_id + 1)
            for idx in range(scan_start, len(candidates)):
                shot = candidates[idx]
                if beam.used_bits & (1 << idx):
                    continue
                if beam.last_id < 0:
                    if not start_ok[idx]:
                        continue
                    slew_deg = math.degrees(_quat_angle_rad(IDENTITY_QUAT, shot.q_bn))
                else:
                    if not pair_ok[beam.last_id, idx]:
                        continue
                    slew_deg = math.degrees(_quat_angle_rad(candidates[beam.last_id].q_bn, shot.q_bn))
                gain_bits = shot.fine_bits & ~beam.covered_bits
                gain_cells = gain_bits.bit_count()
                if gain_cells <= 0:
                    continue
                added_active = max(shot.hold_end - beam.end_time, shot.active_time_s)
                new_covered = beam.covered_bits | shot.fine_bits
                expanded.append(
                    BeamState(
                        selected_ids=beam.selected_ids + (idx,),
                        used_bits=beam.used_bits | (1 << idx),
                        covered_bits=new_covered,
                        covered_cells=new_covered.bit_count(),
                        exact_area_sum_m2=beam.exact_area_sum_m2 + shot.clip_area_m2,
                        active_time_s=beam.active_time_s + added_active,
                        slew_deg_sum=beam.slew_deg_sum + slew_deg,
                        end_time=shot.hold_end,
                        last_id=idx,
                        last_q=shot.q_bn,
                    )
                )
        if not expanded:
            break
        expanded.sort(key=_beam_sort_key, reverse=True)
        beams = _prune_diverse_beams(expanded, BEAM_WIDTH)
        all_beams.extend(beams)

    best = max(all_beams, key=_beam_sort_key)
    return [candidates[idx] for idx in best.selected_ids]


def _beam_sort_key(beam: BeamState) -> Tuple[int, float, float, float]:
    return (beam.covered_cells, beam.exact_area_sum_m2, -beam.active_time_s, -beam.slew_deg_sum)


def _prune_diverse_beams(expanded: Sequence[BeamState], limit: int) -> List[BeamState]:
    kept: List[BeamState] = []
    signatures = set()
    for beam in expanded:
        sig = (beam.last_id, beam.covered_cells, int(round(beam.end_time * 4.0)))
        if sig in signatures:
            continue
        signatures.add(sig)
        kept.append(beam)
        if len(kept) >= limit:
            break
    return kept


def _refine_insert(
    candidates: Sequence[CandidateShot],
    selected: Sequence[CandidateShot],
    start_ok: np.ndarray,
    pair_ok: np.ndarray,
) -> List[CandidateShot]:
    shots = list(selected)
    used = {shot.index for shot in shots}
    changed = True
    while changed:
        changed = False
        covered = _coverage_union(shots)
        best_choice = None
        best_key = None
        for idx, cand in enumerate(candidates):
            if cand.index in used:
                continue
            gain_cells = (cand.fine_bits & ~covered).bit_count()
            if gain_cells <= 0:
                continue
            slot = _find_insert_slot(shots, cand)
            if slot is None:
                continue
            key = (gain_cells, cand.clip_area_m2, -cand.active_time_s, -cand.off_nadir_deg)
            if best_key is None or key > best_key:
                best_key = key
                best_choice = (slot, cand)
        if best_choice is not None:
            insert_idx, cand = best_choice
            shots.insert(insert_idx, cand)
            used.add(cand.index)
            changed = True
    return shots


def _refine_swap(
    candidates: Sequence[CandidateShot],
    selected: Sequence[CandidateShot],
    start_ok: np.ndarray,
    pair_ok: np.ndarray,
) -> List[CandidateShot]:
    shots = list(selected)
    used = {shot.index for shot in shots}
    for idx, current in enumerate(list(shots)):
        others = shots[:idx] + shots[idx + 1 :]
        covered_without = _coverage_union(others)
        current_cov = (covered_without | current.fine_bits).bit_count()
        best_replacement = None
        best_key = (current_cov, current.clip_area_m2, -current.active_time_s, -current.off_nadir_deg)
        for cand in candidates:
            if cand.index in used and cand.index != current.index:
                continue
            prev_shot = shots[idx - 1] if idx > 0 else None
            next_shot = shots[idx + 1] if idx + 1 < len(shots) else None
            if not _fits_between(prev_shot, next_shot, cand):
                continue
            cov = (covered_without | cand.fine_bits).bit_count()
            key = (cov, cand.clip_area_m2, -cand.active_time_s, -cand.off_nadir_deg)
            if key > best_key:
                best_key = key
                best_replacement = cand
        if best_replacement is not None and best_replacement.index != current.index:
            used.remove(current.index)
            used.add(best_replacement.index)
            shots[idx] = best_replacement
    shots.sort(key=lambda shot: shot.t_mid)
    return shots


def _refine_drop(
    selected: Sequence[CandidateShot], start_ok: np.ndarray, pair_ok: np.ndarray
) -> List[CandidateShot]:
    shots = list(selected)
    changed = True
    while changed:
        changed = False
        total = _coverage_union(shots)
        for idx, shot in enumerate(list(shots)):
            others = shots[:idx] + shots[idx + 1 :]
            other_union = _coverage_union(others)
            if other_union == total:
                shots.pop(idx)
                changed = True
                break
    return shots


def _refine_compact(
    candidates: Sequence[CandidateShot],
    selected: Sequence[CandidateShot],
) -> List[CandidateShot]:
    """Replace shots with equivalent-coverage but shorter-window alternatives."""
    shots = list(selected)
    used_indices = {shot.index for shot in shots}
    for idx in range(len(shots)):
        current = shots[idx]
        current_bits = current.fine_bits
        # Compute what bits are uniquely contributed by this shot
        others = shots[:idx] + shots[idx + 1:]
        others_union = _coverage_union(others)
        unique_bits = current_bits & ~others_union

        best_replacement = None
        best_active = current.active_time_s
        for cand in candidates:
            if cand.index in used_indices and cand.index != current.index:
                continue
            # Candidate must cover at least all unique bits of the current shot
            if (cand.fine_bits & unique_bits) != unique_bits:
                continue
            # Candidate must have a shorter active window
            if cand.active_time_s >= best_active - EPS:
                continue
            # Candidate must fit in the sequence
            prev_shot = shots[idx - 1] if idx > 0 else None
            next_shot = shots[idx + 1] if idx + 1 < len(shots) else None
            if not _fits_between(prev_shot, next_shot, cand):
                continue
            best_active = cand.active_time_s
            best_replacement = cand
        if best_replacement is not None and best_replacement.index != current.index:
            used_indices.discard(current.index)
            used_indices.add(best_replacement.index)
            shots[idx] = best_replacement
    shots.sort(key=lambda shot: shot.t_mid)
    return shots


def _coverage_union(shots: Sequence[CandidateShot]) -> int:
    bits = 0
    for shot in shots:
        bits |= shot.fine_bits
    return bits


def _find_insert_slot(selected: Sequence[CandidateShot], shot: CandidateShot) -> int | None:
    insert_idx = 0
    while insert_idx < len(selected) and selected[insert_idx].t_mid < shot.t_mid:
        insert_idx += 1
    if _fits_with_neighbors(list(selected), insert_idx, shot):
        return insert_idx
    return None


def _fits_with_neighbors(selected: Sequence[CandidateShot], insert_idx: int, shot: CandidateShot) -> bool:
    prev = selected[insert_idx - 1] if insert_idx > 0 else None
    nxt = selected[insert_idx] if insert_idx < len(selected) else None
    return _fits_between(prev, nxt, shot)


def _fits_between(
    prev: CandidateShot | None, nxt: CandidateShot | None, shot: CandidateShot
) -> bool:
    if prev is not None:
        if shot.hold_start + EPS < prev.hold_end + _slew_time_s(prev.q_bn, shot.q_bn):
            return False
    else:
        if shot.hold_start + EPS < _slew_time_s(IDENTITY_QUAT, shot.q_bn):
            return False
    if nxt is not None:
        if nxt.hold_start + EPS < shot.hold_end + _slew_time_s(shot.q_bn, nxt.q_bn):
            return False
    return True


def _synthesize_attitude(
    selected: Sequence[CandidateShot], integration_s: float, pass_duration_s: float
) -> List[Dict[str, Any]]:
    samples: List[Tuple[float, np.ndarray]] = [(0.0, IDENTITY_QUAT.copy())]
    current_q = IDENTITY_QUAT.copy()
    current_time = 0.0
    for shot in selected:
        angle_rad = _quat_angle_rad(current_q, shot.q_bn)
        angle_deg = math.degrees(angle_rad)

        # Available time for the slew: from current_time to shot.hold_start
        available_time = shot.hold_start - current_time
        if available_time < EPS or angle_rad < 1e-8:
            # No slew needed or no time available
            if current_time < shot.hold_start - EPS:
                _append_constant(samples, current_time, shot.hold_start, current_q)
            _add_sample(samples, shot.hold_start, shot.q_bn)
        else:
            # Compute slow slew rate: use all available time, but respect bounds
            min_slew_time = angle_deg / DESIGN_SLEW_RATE_DPS  # fastest possible
            max_slew_time = angle_deg / max(MIN_SLOW_SLEW_RATE_DPS, 0.01)  # slowest allowed

            # Use as much available time as possible for the slew
            actual_slew_time = min(available_time, max_slew_time)
            actual_slew_time = max(actual_slew_time, min_slew_time)  # never faster than design rate

            slew_end = shot.hold_start
            slew_start = slew_end - actual_slew_time

            # Ensure slew_start >= current_time
            if slew_start < current_time:
                slew_start = current_time
                actual_slew_time = slew_end - slew_start

            # If there's still idle time before the slow slew starts, hold constant
            if slew_start > current_time + EPS:
                _append_constant(samples, current_time, slew_start, current_q)

            if actual_slew_time > EPS:
                _append_slew(samples, slew_start, slew_end, current_q, shot.q_bn)
            else:
                _add_sample(samples, slew_end, shot.q_bn)

        shutter_end = shot.t_start + integration_s
        _add_sample(samples, shot.hold_start, shot.q_bn)
        _add_sample(samples, shot.t_start, shot.q_bn)
        _add_sample(samples, shutter_end, shot.q_bn)
        _add_sample(samples, shot.hold_end, shot.q_bn)
        current_q = shot.q_bn
        current_time = shot.hold_end

    final_time = pass_duration_s if not selected else max(selected[-1].hold_end, selected[-1].t_start + integration_s)
    if final_time > current_time + EPS:
        _append_constant(samples, current_time, final_time, current_q)
    elif not selected:
        _add_sample(samples, pass_duration_s, current_q)
    return _finalize_attitude(samples)


def _append_constant(samples: List[Tuple[float, np.ndarray]], start_t: float, end_t: float, q: np.ndarray) -> None:
    if end_t <= start_t + EPS:
        _add_sample(samples, end_t, q)
        return
    _add_sample(samples, start_t, q)
    t = start_t + HOLD_SAMPLE_DT_S
    while t < end_t - EPS:
        _add_sample(samples, t, q)
        t += HOLD_SAMPLE_DT_S
    _add_sample(samples, end_t, q)


def _append_slew(
    samples: List[Tuple[float, np.ndarray]],
    start_t: float,
    end_t: float,
    q0: np.ndarray,
    q1: np.ndarray,
) -> None:
    if end_t <= start_t + EPS:
        _add_sample(samples, end_t, q1)
        return
    _add_sample(samples, start_t, q0)
    t = start_t + SLEW_SAMPLE_DT_S
    while t <= end_t - MIN_SAMPLE_DT_S + EPS:
        u = (t - start_t) / max(end_t - start_t, 1e-12)
        _add_sample(samples, t, _slerp(q0, q1, u))
        t += SLEW_SAMPLE_DT_S
    _add_sample(samples, end_t, q1)


def _add_sample(samples: List[Tuple[float, np.ndarray]], t: float, q: np.ndarray) -> None:
    qn = _quat_normalize(q)
    if samples:
        last_t, last_q = samples[-1]
        if float(np.dot(last_q, qn)) < 0.0:
            qn = -qn
        if t < last_t - EPS:
            return
        if abs(t - last_t) <= EPS:
            samples[-1] = (last_t, qn)
            return
    samples.append((float(t), qn))


def _finalize_attitude(samples: List[Tuple[float, np.ndarray]]) -> List[Dict[str, Any]]:
    cleaned: List[Tuple[float, np.ndarray]] = []
    for t, q in samples:
        qn = _quat_normalize(q)
        if cleaned and abs(t - cleaned[-1][0]) <= EPS:
            prev_q = cleaned[-1][1]
            if float(np.dot(prev_q, qn)) < 0.0:
                qn = -qn
            cleaned[-1] = (cleaned[-1][0], qn)
            continue
        if cleaned:
            prev_t, prev_q = cleaned[-1]
            if float(np.dot(prev_q, qn)) < 0.0:
                qn = -qn
            if t - prev_t < MIN_SAMPLE_DT_S - 1e-9 and _quat_angle_rad(prev_q, qn) < math.radians(1e-4):
                continue
        cleaned.append((t, qn))

    if not cleaned:
        cleaned = [(0.0, IDENTITY_QUAT.copy()), (1.0, IDENTITY_QUAT.copy())]
    elif len(cleaned) == 1:
        cleaned.append((cleaned[0][0] + 1.0, cleaned[0][1].copy()))

    return [
        {"t": round(float(t), 6), "q_BN": [float(v) for v in _quat_normalize(q)]}
        for t, q in cleaned
    ]


def _off_nadir_deg(r_sat_ecef: np.ndarray, target_ecef: np.ndarray, local_up_ecef: np.ndarray) -> float:
    # Satellite-centric off-nadir: angle between boresight direction and satellite nadir
    # This matches the scorer's definition in geometry.py
    boresight = _normalize(target_ecef - r_sat_ecef)
    sat_nadir = -r_sat_ecef / max(float(np.linalg.norm(r_sat_ecef)), 1e-12)
    cos_off = float(np.dot(boresight, sat_nadir))
    cos_off = max(-1.0, min(1.0, cos_off))
    return math.degrees(math.acos(cos_off))


def _off_nadir_series_deg(state_r_ecef: np.ndarray, target_ecef: np.ndarray) -> np.ndarray:
    # Satellite-centric: boresight direction vs satellite nadir (-r_sat_hat)
    los = target_ecef[None, :] - state_r_ecef
    los_norm = np.linalg.norm(los, axis=1, keepdims=True)
    boresight = los / np.maximum(los_norm, 1e-12)
    sat_nadir = -state_r_ecef / np.maximum(np.linalg.norm(state_r_ecef, axis=1, keepdims=True), 1e-12)
    cos_off = np.sum(boresight * sat_nadir, axis=1)
    cos_off = np.clip(cos_off, -1.0, 1.0)
    return np.degrees(np.arccos(cos_off))


def _off_nadir_series_deg_to_points(r_sat_ecef: np.ndarray, point_ecef: np.ndarray) -> np.ndarray:
    # Satellite-centric: boresight direction vs satellite nadir (-r_sat_hat)
    los = point_ecef - r_sat_ecef[None, :]
    los_norm = np.linalg.norm(los, axis=1, keepdims=True)
    boresight = los / np.maximum(los_norm, 1e-12)
    sat_nadir = -r_sat_ecef / max(float(np.linalg.norm(r_sat_ecef)), 1e-12)
    cos_off = np.sum(boresight * sat_nadir[None, :], axis=1)
    cos_off = np.clip(cos_off, -1.0, 1.0)
    return np.degrees(np.arccos(cos_off))


def _pick_local_minima(off_deg: np.ndarray, max_off_deg: float, limit: int) -> List[int]:
    minima: List[int] = []
    for idx in range(len(off_deg)):
        val = float(off_deg[idx])
        if val > max_off_deg + 1.5:
            continue
        left = float(off_deg[idx - 1]) if idx > 0 else float("inf")
        right = float(off_deg[idx + 1]) if idx + 1 < len(off_deg) else float("inf")
        if val <= left + 1e-9 and val <= right + 1e-9:
            minima.append(idx)
    if not minima:
        best = int(np.argmin(off_deg))
        if float(off_deg[best]) <= max_off_deg + 1.5:
            minima = [best]
    minima.sort(key=lambda idx: float(off_deg[idx]))
    kept: List[int] = []
    for idx in minima:
        if any(abs(idx - other) < 6 for other in kept):
            continue
        kept.append(idx)
        if len(kept) >= limit:
            break
    return kept


def _pick_eval_indices(off_deg: np.ndarray, max_off_deg: float) -> List[int]:
    accessible = np.flatnonzero(off_deg <= max_off_deg + 0.75)
    if accessible.size == 0:
        return []
    minima = _pick_local_minima(off_deg, max_off_deg, MAX_LOCAL_MINIMA)
    chosen = set(minima)
    step = max(4, accessible.size // 16)
    for idx in accessible[::step]:
        chosen.add(int(idx))
    chosen.add(int(accessible[0]))
    chosen.add(int(accessible[-1]))
    for idx_min in minima:
        for offset in NEIGHBOR_OFFSETS:
            idx = idx_min + offset
            if 0 <= idx < len(off_deg) and float(off_deg[idx]) <= max_off_deg + 1.25:
                chosen.add(idx)
    return sorted(chosen)


def _make_stare_quaternion(state: OrbitState, aim_ecef: np.ndarray, east_ecef: np.ndarray, roll_deg: float) -> np.ndarray:
    los_ecef = aim_ecef - state.r_ecef
    los_hat_eci = state.rot_ecef_to_eci @ _normalize(los_ecef)
    base_axis_eci = state.rot_ecef_to_eci @ east_ecef
    base_axis_eci = base_axis_eci - float(np.dot(base_axis_eci, los_hat_eci)) * los_hat_eci
    if float(np.linalg.norm(base_axis_eci)) < 1e-8:
        base_axis_eci = state.v_eci - float(np.dot(state.v_eci, los_hat_eci)) * los_hat_eci
    base_axis_eci = _normalize(base_axis_eci)
    v_axis = _normalize(np.cross(los_hat_eci, base_axis_eci))
    roll_rad = math.radians(roll_deg)
    x_axis = _normalize(math.cos(roll_rad) * base_axis_eci + math.sin(roll_rad) * v_axis)
    y_axis = _normalize(np.cross(los_hat_eci, x_axis))
    return _rot_to_quat_xyzw(np.column_stack([x_axis, y_axis, los_hat_eci]))


def _local_east_ecef(lon_deg: float) -> np.ndarray:
    lon_rad = math.radians(lon_deg)
    east = np.array([-math.sin(lon_rad), math.cos(lon_rad), 0.0], dtype=float)
    return _normalize(east)


def _build_corner_dirs(fov_deg: Tuple[float, float]) -> np.ndarray:
    fx = math.radians(fov_deg[0]) * 0.5
    fy = math.radians(fov_deg[1]) * 0.5
    tx = math.tan(fx)
    ty = math.tan(fy)
    dirs = np.array(
        [
            [tx, ty, 1.0],
            [-tx, ty, 1.0],
            [-tx, -ty, 1.0],
            [tx, -ty, 1.0],
        ],
        dtype=float,
    )
    return np.array([_normalize(d) for d in dirs], dtype=float)


def _project_footprint_xy(state_q_bn: np.ndarray, state: OrbitState, projection: LocalProjection, corner_dirs_b: np.ndarray) -> np.ndarray | None:
    r_bn = _quat_to_rot_bn(state_q_bn)
    hits_xy: List[Tuple[float, float]] = []
    for d_b in corner_dirs_b:
        d_eci = r_bn @ d_b
        d_ecef = state.rot_eci_to_ecef @ d_eci
        hit = _ray_ellipsoid_intersect(state.r_ecef, d_ecef)
        if hit is None:
            return None
        lat_rad, lon_rad, _ = _ecef_to_llh(hit)
        hits_xy.append(projection.to_xy(math.degrees(lat_rad), math.degrees(lon_rad)))
    return _order_polygon_xy(np.array(hits_xy, dtype=float))


def _ray_ellipsoid_intersect(origin: np.ndarray, direction: np.ndarray) -> np.ndarray | None:
    scale = np.array([1.0 / WGS84_A, 1.0 / WGS84_A, 1.0 / WGS84_B], dtype=float)
    o = origin * scale
    d = direction * scale
    a = float(np.dot(d, d))
    b = 2.0 * float(np.dot(o, d))
    c = float(np.dot(o, o)) - 1.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0 or a < 1e-18:
        return None
    sqrt_disc = math.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)
    if t1 >= 0.0:
        t = t1
    elif t2 >= 0.0:
        t = t2
    else:
        return None
    return origin + t * direction


def _order_polygon_xy(points_xy: np.ndarray) -> np.ndarray:
    centroid = np.mean(points_xy, axis=0)
    angles = np.arctan2(points_xy[:, 1] - centroid[1], points_xy[:, 0] - centroid[0])
    order = np.argsort(angles)
    return points_xy[order]


def _points_in_convex_quad(polygon_xy: np.ndarray, point_xy: np.ndarray) -> np.ndarray:
    if polygon_xy.shape != (4, 2):
        return np.zeros(len(point_xy), dtype=bool)
    area2 = 0.0
    for i in range(4):
        x0, y0 = polygon_xy[i]
        x1, y1 = polygon_xy[(i + 1) % 4]
        area2 += x0 * y1 - y0 * x1
    if abs(area2) < 1e-9:
        return np.zeros(len(point_xy), dtype=bool)
    edges = np.roll(polygon_xy, -1, axis=0) - polygon_xy
    rel = point_xy[None, :, :] - polygon_xy[:, None, :]
    cross = edges[:, 0, None] * rel[:, :, 1] - edges[:, 1, None] * rel[:, :, 0]
    if area2 > 0.0:
        return np.all(cross >= -1e-6, axis=0)
    return np.all(cross <= 1e-6, axis=0)


def _mask_to_bitset(mask: np.ndarray) -> int:
    packed = np.packbits(mask.astype(np.uint8), bitorder="little")
    return int.from_bytes(packed.tobytes(), byteorder="little", signed=False)


def _clip_convex_polygon(subject_xy: np.ndarray, clip_xy: np.ndarray) -> np.ndarray:
    output = np.array(subject_xy, dtype=float)
    if output.size == 0:
        return np.empty((0, 2), dtype=float)
    clip_sign = 1.0 if _polygon_area_signed(clip_xy) >= 0.0 else -1.0
    for i in range(len(clip_xy)):
        a = clip_xy[i]
        b = clip_xy[(i + 1) % len(clip_xy)]
        input_poly = output
        if input_poly.size == 0:
            break
        output_pts: List[np.ndarray] = []
        prev = input_poly[-1]
        prev_inside = _is_inside_clip(prev, a, b, clip_sign)
        for curr in input_poly:
            curr_inside = _is_inside_clip(curr, a, b, clip_sign)
            if curr_inside:
                if not prev_inside:
                    inter = _segment_line_intersection(prev, curr, a, b)
                    if inter is not None:
                        output_pts.append(inter)
                output_pts.append(curr)
            elif prev_inside:
                inter = _segment_line_intersection(prev, curr, a, b)
                if inter is not None:
                    output_pts.append(inter)
            prev = curr
            prev_inside = curr_inside
        output = np.array(output_pts, dtype=float)
    return output


def _is_inside_clip(point: np.ndarray, a: np.ndarray, b: np.ndarray, sign: float) -> bool:
    edge = b - a
    rel = point - a
    cross = edge[0] * rel[1] - edge[1] * rel[0]
    return sign * cross >= -1e-9


def _segment_line_intersection(p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    r = p1 - p0
    s = b - a
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-12:
        return None
    t = ((a[0] - p0[0]) * s[1] - (a[1] - p0[1]) * s[0]) / denom
    return p0 + t * r


def _point_in_polygon(x: float, y: float, polygon_xy: np.ndarray) -> bool:
    inside = False
    j = len(polygon_xy) - 1
    for i in range(len(polygon_xy)):
        xi, yi = polygon_xy[i]
        xj, yj = polygon_xy[j]
        if _point_on_segment(x, y, xi, yi, xj, yj):
            return True
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / max(yj - yi, 1e-15) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _point_on_segment(
    x: float, y: float, x0: float, y0: float, x1: float, y1: float, tol: float = 1e-8
) -> bool:
    cross = (x - x0) * (y1 - y0) - (y - y0) * (x1 - x0)
    if abs(cross) > tol:
        return False
    dot = (x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)
    if dot < -tol:
        return False
    sq_len = (x1 - x0) ** 2 + (y1 - y0) ** 2
    if dot - sq_len > tol:
        return False
    return True


def _polygon_area_signed(points_xy: np.ndarray) -> float:
    if len(points_xy) < 3:
        return 0.0
    x0 = points_xy[:, 0]
    y0 = points_xy[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)
    return 0.5 * float(np.sum(x0 * y1 - y0 * x1))


def _polygon_bounds(points_xy: np.ndarray) -> Tuple[float, float, float, float]:
    return (
        float(np.min(points_xy[:, 0])),
        float(np.max(points_xy[:, 0])),
        float(np.min(points_xy[:, 1])),
        float(np.max(points_xy[:, 1])),
    )


def _polygon_extents(points_xy: np.ndarray) -> Tuple[float, float]:
    xmin, xmax, ymin, ymax = _polygon_bounds(points_xy)
    return xmax - xmin, ymax - ymin


def _slew_time_s(q0: np.ndarray, q1: np.ndarray) -> float:
    angle = _quat_angle_rad(q0, q1)
    if angle < 1e-8:
        return 0.0
    return max(angle / DESIGN_SLEW_RATE_RADPS, MIN_SAMPLE_DT_S)


def _nominal_half_frame_m(state: OrbitState, fov_deg: Tuple[float, float]) -> float:
    alt_m = float(np.linalg.norm(state.r_ecef)) - WGS84_A
    fx = math.radians(fov_deg[0]) * 0.5
    fy = math.radians(fov_deg[1]) * 0.5
    return alt_m * max(math.tan(fx), math.tan(fy))
