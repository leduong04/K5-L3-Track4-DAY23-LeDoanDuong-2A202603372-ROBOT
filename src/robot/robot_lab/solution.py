"""Day 23 · Robot · các hàm bạn viết (TODO 1-8).

Mỗi TODO là một hàm nhỏ (5-20 dòng). ``tracker.py`` (given) gọi các hàm này theo đúng
vòng lặp tracking-by-detection: predict → (bù chuyển động camera) → cost → gán → update →
vòng đời. Chạy test của từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước trong file này
* Box ảnh: ``[x1, y1, x2, y2]`` (pixel). Trạng thái KF của một track:
  ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (tâm, kích thước, và vận tốc của chúng, px và px/s).
* Phép đo: ``z = [cx, cy, w, h]``, nên ``H = [I4 | 0]``.
* Cost càng nhỏ càng giống. ``INF_COST`` nghĩa là "cặp này bị gate loại, không được ghép".
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6

__all__ = ["kf_predict", "kf_update", "iou_cost", "associate", "lifecycle_step", "two_stage_associate",
           "fuse_appearance", "ema_update", "cmc_warp", "INF_COST"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict của Kalman filter với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái gồm ``n`` đại lượng vị trí rồi ``n`` vận tốc tương ứng: ``x = [p (n), v (n)]``.
    Mô hình: ``p' = p + v dt``, ``v' = v`` và một gia tốc trắng chưa biết, độ lệch chuẩn
    ``sigma_a`` mỗi trục (discrete white-noise acceleration).

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,) trạng thái. P: (2n, 2n) hiệp phương sai. dt: bước thời gian (s).
        sigma_a: số hoặc mảng (n,) độ lệch chuẩn gia tốc mỗi trục.

    Returns:
        ``(x_pred, P_pred)``, mảng mới (không sửa ``x``, ``P`` đầu vào).
    """
    # >>> TODO 1
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    n = x.shape[0] // 2
    sigma_a = np.asarray(sigma_a, dtype=float)
    if sigma_a.ndim == 0:
        sigma_a = np.full(n, float(sigma_a))
    I = np.eye(n)
    F = np.block([[I, dt * I], [np.zeros((n, n)), I]])
    G = np.vstack([0.5 * dt ** 2 * I, dt * I])
    Q = G @ np.diag(sigma_a ** 2) @ G.T
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H):
    """Bước update: trộn dự đoán với phép đo theo độ bất định của từng bên.

    * innovation ``y = z - H x``, ``S = H P H^T + R``, gain ``K = P H^T S^-1``
    * ``x' = x + K y``
    * dạng Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T`` (luôn đối xứng, xác định dương)
    * ``NIS = y^T S^-1 y``: nếu bộ lọc trung thực, trung bình NIS ≈ số chiều của z.

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    H = np.asarray(H, dtype=float)
    y = z - H @ x
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    x_new = x + K @ y
    I = np.eye(P.shape[0])
    A = I - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    nis = float(y @ np.linalg.solve(S, y))
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def iou_cost(track_boxes, det_boxes, min_iou=0.2):
    """Ma trận cost ``1 - IoU`` giữa box dự đoán của track và box detection, có gate.

    ``IoU = diện tích giao / diện tích hợp``. Cặp có ``IoU < min_iou`` nhận ``INF_COST``.

    Args:
        track_boxes: (T, 4). det_boxes: (D, 4). Box ``[x1, y1, x2, y2]``.

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    track_boxes = np.asarray(track_boxes, dtype=float)
    det_boxes = np.asarray(det_boxes, dtype=float)
    T, D = track_boxes.shape[0], det_boxes.shape[0]
    if T == 0 or D == 0:
        return np.zeros((T, D))
    x1 = np.maximum(track_boxes[:, 0:1], det_boxes[None, :, 0])
    y1 = np.maximum(track_boxes[:, 1:2], det_boxes[None, :, 1])
    x2 = np.minimum(track_boxes[:, 2:3], det_boxes[None, :, 2])
    y2 = np.minimum(track_boxes[:, 3:4], det_boxes[None, :, 3])
    inter_w = np.maximum(x2 - x1, 0.0)
    inter_h = np.maximum(y2 - y1, 0.0)
    inter = inter_w * inter_h
    area_t = (track_boxes[:, 2] - track_boxes[:, 0]) * (track_boxes[:, 3] - track_boxes[:, 1])
    area_d = (det_boxes[:, 2] - det_boxes[:, 0]) * (det_boxes[:, 3] - det_boxes[:, 1])
    union = area_t[:, None] + area_d[None, :] - inter
    iou = inter / np.maximum(union, 1e-12)
    cost = 1.0 - iou
    cost[iou < min_iou] = INF_COST
    return cost
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp: lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột đó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép (đó là gate).

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``: ``matches`` là list ``(row, col)``
        tăng dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    cost = np.asarray(cost, dtype=float)
    T, D = cost.shape
    if T == 0 or D == 0:
        return [], list(range(T)), list(range(D))
    if method == "hungarian":
        c = np.where(cost > max_cost, INF_COST, cost)
        rows, cols = linear_sum_assignment(c)
        used_rows = set()
        used_cols = set()
        matches = []
        for r, cidx in zip(rows.tolist(), cols.tolist()):
            if c[r, cidx] <= max_cost:
                matches.append((int(r), int(cidx)))
                used_rows.add(r)
                used_cols.add(cidx)
    elif method == "greedy":
        c = cost.copy()
        used_rows = set()
        used_cols = set()
        matches = []
        flat_order = np.argsort(c, axis=None)
        for idx in flat_order:
            r = int(idx // D)
            cidx = int(idx % D)
            if r in used_rows or cidx in used_cols:
                continue
            if c[r, cidx] > max_cost:
                break
            matches.append((r, cidx))
            used_rows.add(r)
            used_cols.add(cidx)
    else:
        raise ValueError(f"unknown method {method!r}")
    matches.sort(key=lambda m: m[0])
    unmatched_rows = [i for i in range(T) if i not in used_rows]
    unmatched_cols = [j for j in range(D) if j not in used_cols]
    return matches, unmatched_rows, unmatched_cols
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=30):
    """Cập nhật vòng đời của một track sau một khung (sửa tại chỗ và trả lại ``track``).

    ``track`` có ``state`` ∈ {"tentative", "confirmed", "deleted"}, ``hits`` (số lần được ghép)
    và ``time_since_update`` (số khung liên tiếp không được ghép).

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; track "tentative" đủ ``n_init``
      lần ghép thì thành "confirmed".
    * Không được ghép: ``time_since_update += 1``; track "tentative" bị xoá ngay (DeepSORT);
      track "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            track["state"] = "deleted"
        elif track["state"] == "confirmed" and track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.6, low=0.1, method="hungarian",
                        max_cost_1=0.8, max_cost_2=0.5):
    """Ghép hai tầng kiểu ByteTrack: detection điểm thấp vẫn có giá trị.

    1. Tầng 1: mọi track trong ``track_idx`` với detection có ``score >= high``,
       gate ``max_cost_1``.
    2. Tầng 2: track còn lại của tầng 1 với detection ``low <= score < high``, gate chặt hơn
       ``max_cost_2`` (detection điểm thấp dễ là nhiễu, nên chỉ nhận khi rất khớp).
    3. Detection điểm thấp không được ghép thì bỏ (không sinh track mới).

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.
        track_idx: list chỉ số track tham gia. det_scores: (D,) điểm của mọi detection.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc (không phải chỉ số
        trong list con); ``matches`` là list ``(track, det)``.
    """
    # >>> TODO 6
    det_scores = np.asarray(det_scores, dtype=float)
    D = det_scores.shape[0]
    high_dets = [j for j in range(D) if det_scores[j] >= high]
    low_dets = [j for j in range(D) if low <= det_scores[j] < high]
    used_tracks = set()
    used_dets = set()
    matches = []
    # Tầng 1: mọi track vs detection điểm cao
    if track_idx and high_dets:
        c1 = cost_fn(track_idx, high_dets)
        m1, _, _ = associate(c1, method, max_cost_1)
        for ti, di in m1:
            matches.append((track_idx[ti], high_dets[di]))
            used_tracks.add(track_idx[ti])
            used_dets.add(high_dets[di])
    # Tầng 2: track còn lại vs detection điểm thấp (gate chặt hơn)
    remaining_tracks = [t for t in track_idx if t not in used_tracks]
    if remaining_tracks and low_dets:
        c2 = cost_fn(remaining_tracks, low_dets)
        m2, _, _ = associate(c2, method, max_cost_2)
        for ti, di in m2:
            matches.append((remaining_tracks[ti], low_dets[di]))
            used_tracks.add(remaining_tracks[ti])
            used_dets.add(low_dets[di])
    unmatched_tracks = [t for t in track_idx if t not in used_tracks]
    unmatched_high_dets = [j for j in high_dets if j not in used_dets]
    matches.sort(key=lambda m: m[0])
    return matches, unmatched_tracks, unmatched_high_dets
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
def fuse_appearance(iou_c, track_emb, det_emb, proximity=0.5, app_thresh=0.25):
    """Trộn cost vị trí (1 - IoU) với cost ngoại hình theo luật của BoT-SORT.

    ``d_app = 1 - cos(track_emb, det_emb)`` (vector đã chuẩn hoá độ dài 1).
    * ``d_app`` bị đặt = 1 (vô dụng) khi ``d_app > app_thresh`` **hoặc** ``iou_c > proximity``
      (hai box ở quá xa nhau thì không tin ngoại hình);
    * còn lại ``d_app = d_app / 2``;
    * ``cost = min(iou_c, d_app)``. Giữ ``INF_COST`` của ``iou_c`` nếu gate IoU đã loại cặp đó.

    Args:
        iou_c: (T, D) cost từ TODO 3. track_emb: (T, E). det_emb: (D, E).
    """
    # >>> TODO 7
    iou_c = np.asarray(iou_c, dtype=float)
    track_emb = np.asarray(track_emb, dtype=float)
    det_emb = np.asarray(det_emb, dtype=float)
    T, D = iou_c.shape
    if T == 0 or D == 0:
        return iou_c.copy()
    d_app = 1.0 - (track_emb @ det_emb.T)
    distrust = (d_app > app_thresh) | (iou_c > proximity)
    d_app = np.where(distrust, 1.0, d_app / 2.0)
    cost = np.minimum(iou_c, d_app)
    cost = np.where(iou_c == INF_COST, INF_COST, cost)
    return cost
    # <<< TODO 7


def ema_update(track_emb, det_emb, alpha=0.9):
    """Cập nhật đặc trưng ngoại hình của track: ``e = alpha e + (1 - alpha) f``, rồi chuẩn hoá.

    Track chưa có đặc trưng (``track_emb is None``) lấy ``det_emb``. Kết quả luôn được chuẩn hoá về độ dài 1,
    kể cả lần đầu. (Thuộc TODO 7.)
    """
    # >>> TODO 7b
    det_emb = np.asarray(det_emb, dtype=float)
    if track_emb is None:
        e = det_emb.copy()
    else:
        e = alpha * np.asarray(track_emb, dtype=float) + (1.0 - alpha) * det_emb
    norm = np.linalg.norm(e)
    if norm > 0:
        e = e / norm
    return e
    # <<< TODO 7b


# ----------------------------------------------------------------------------- TODO 8
def cmc_warp(x, Hmat):
    """Bù chuyển động camera: dời tâm box dự đoán theo homography ``Hmat`` (3x3).

    Robot quay → cả ảnh trượt ngang. ``Hmat`` (cho sẵn, từ yaw odometry) biến điểm ảnh khung
    trước sang khung này. Dời tâm ``(cx, cy)`` theo ``Hmat`` (toạ độ thuần nhất, chia cho
    thành phần thứ ba); giữ nguyên ``w, h`` và vận tốc. Trả trạng thái mới, không sửa ``x``.

    Đây là phép **xấp xỉ chỉ dời tâm** (đủ cho cú quay nhỏ mỗi khung). BoT-SORT dời cả trạng thái và
    hiệp phương sai theo phép biến đổi ảnh ước lượng từ feature; ở đây yaw lấy từ odometry.
    """
    # >>> TODO 8
    x = np.asarray(x, dtype=float).copy()
    Hmat = np.asarray(Hmat, dtype=float)
    p = Hmat @ np.array([x[0], x[1], 1.0])
    x_new = x.copy()
    x_new[0] = p[0] / p[2]
    x_new[1] = p[1] / p[2]
    return x_new
    # <<< TODO 8


# ============================================================================= BONUS (không bắt buộc)
def reid_lookup(gallery, det_emb, max_dist=0.15):
    """BONUS · Re-ID dài hạn: người ra khỏi khung hình rồi quay lại có lấy lại được ID cũ không?

    ``gallery`` là list ``(track_id, emb)`` của các track "confirmed" đã bị xoá gần đây (đặc trưng EMA,
    độ dài 1). Tìm phần tử có ``1 - cos(emb, det_emb)`` nhỏ nhất; trả ``track_id`` nếu khoảng cách đó
    ``<= max_dist``, ngược lại ``None``. Bật bằng ``Config(appearance=True, reid_memory=...)``.
    Cảnh báo: hai người mặc giống nhau sẽ bị nhận nhầm. Đo cả IDSW lẫn HOTA trước khi kết luận.
    """
    # >>> BONUS
    if not gallery:
        return None
    det_emb = np.asarray(det_emb, dtype=float)
    best_id = None
    best_dist = np.inf
    for tid, emb in gallery:
        emb = np.asarray(emb, dtype=float)
        d = 1.0 - float(emb @ det_emb)
        if d < best_dist:
            best_dist = d
            best_id = tid
    if best_dist <= max_dist:
        return best_id
    return None
    # <<< BONUS
