"""Export only numeric parameters from the locally trained round 3 classifier."""
import hashlib
import io
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.services.camera_advisor import ADVISOR_PATH, CameraAdvisor

SOURCE = ROOT / 'experiments/clip_cpu_bread14_round3_20261130/models/augmented14.joblib'
# This offline converter only accepts the reviewed local training output.
SOURCE_SHA256 = 'd9883b0bd3477260ab8e25de4c472f7db7d22d88346782f6281d01bd2ae3eb74'


def main():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('Unexpected training artifact')
    model = joblib.load(io.BytesIO(raw))
    advisor = CameraAdvisor(model.classes_, model.coef_, model.intercept_)
    ADVISOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ADVISOR_PATH.open('xb') as output:
        np.savez(output, ids=advisor.ids, weights=advisor.weights, bias=advisor.bias)
    print('Exported', len(advisor.ids), 'classes to', ADVISOR_PATH.name)


if __name__ == '__main__':
    main()
