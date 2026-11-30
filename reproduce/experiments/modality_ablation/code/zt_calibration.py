import numpy as np
TAU=2*np.pi
TIE_TOLERANCE=32*np.finfo(float).eps
DEGENERACY_TOLERANCE=1e-12
def fit_calibration(training_phase_rad, training_sample_zt_h):
    phase = np.asarray(training_phase_rad, dtype=float)
    zt = np.asarray(training_sample_zt_h, dtype=float)
    if phase.ndim != 1 or phase.shape != zt.shape or not phase.size:
        raise ValueError("Calibration requires equally sized, nonempty training vectors")
    if not np.isfinite(phase).all() or not np.isfinite(zt).all():
        raise ValueError("Calibration inputs must be finite")
    if np.any((zt < 0) | (zt >= 24)):
        raise ValueError("Sample ZT must lie in [0, 24)")
    moments = np.array([np.mean(np.exp(1j * (zt * np.pi / 12 - sign * phase)))
                        for sign in (1, -1)])
    scores = np.abs(moments)
    selected = int(scores[1] > scores[0] + TIE_TOLERANCE)
    sign = (1, -1)[selected]
    weak = bool(scores[selected] <= DEGENERACY_TOLERANCE)
    shift = 0.0 if weak else float(np.angle(moments[selected]))
    return dict(sign=sign, shift_rad=shift, shift_h=shift * 12 / np.pi,
                r_plus=float(scores[0]), r_minus=float(scores[1]),
                r_gap=float(abs(scores[0] - scores[1])), selected_resultant=float(scores[selected]),
                n_train=int(phase.size),
                direction_tied=bool(abs(scores[0] - scores[1]) <= TIE_TOLERANCE),
                offset_unidentified=weak,
                constant_training_phase=bool(abs(np.mean(np.exp(1j * phase))) >= 1 - DEGENERACY_TOLERANCE),
                degenerate=weak or bool(abs(scores[0] - scores[1]) <= TIE_TOLERANCE))

def apply_calibration(phase_rad, parameters):
    return np.mod(parameters["sign"] * np.asarray(phase_rad) + parameters["shift_rad"], TAU)

def circular_error_h(predicted, truth):
    return np.abs(np.angle(np.exp(1j * (np.asarray(predicted) - np.asarray(truth))))) * 12 / np.pi
