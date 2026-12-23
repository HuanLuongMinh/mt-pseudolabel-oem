"""T8 - L_u = (1/|Omega|) sum w CE(p^s, y_hat), |Omega| = 8 (NOT sum w, NOT 9 with padding); L = L_sup + L_u
(lambda_u = 1); no gradient on pixels with w = 0. Computed through B's mt_losses with logits built so that the
student's softmax gives the example's p^s."""
import pytest
import torch

from _dawf_helpers import LogitsIdentity, labeled_example_batch, unlabeled_example_batch
from mt_dawf.rules import make_rule
from mt_dawf.threshold import ThresholdState
from mt_oem.engine.losses import mt_losses

TOL = 1e-6


def _batch_omega8(J):
    """Sample 1 (U2) fully padding after mixing, so Omega = the 8 valid pixels of mixed sample 0:
    U1 column 0 marked padding (overwritten in sample 0 by U2's column 0), U2 columns 1-2 padding, box of sample 1 =
    column 0 (taken from U1 -> padding)."""
    pad_u1 = [row[:] for row in J['T6']['U1_pad']]
    for r in range(3):
        pad_u1[r][0] = 1
    pad_u2 = [[0, 1, 1]] * 3
    box1 = [[1, 0, 0]] * 3
    bu = unlabeled_example_batch(J, pad_u1=pad_u1, pad_u2=pad_u2, box1=box1)
    bu['img_s'] = bu['img_s'].clone().requires_grad_(True)
    return bu


def _rule(J, name):
    if name == 'dawf':
        st = ThresholdState(nclass=J['C'])
        st.t = J['T4']['t']
        return make_rule('dawf', 0.95, st)
    return make_rule('fixed', float(name.split('_')[1]), None)


@pytest.mark.parametrize('name', ['fixed_0.95', 'fixed_0.80', 'dawf'])
def test_T08_loss_divided_by_omega(J, name):
    T8 = J['T8']
    bu = _batch_omega8(J)
    loss_sup, loss_u, aux = mt_losses(LogitsIdentity(), LogitsIdentity(), labeled_example_batch(J), bu,
                                      _rule(J, name), 0.95, False, torch.device('cpu'))
    assert aux['sums']['n_omega'] == T8['omega']
    assert aux['y_hat'][0].tolist() == J['T6']['mix_y']
    assert aux['w'][0].int().tolist() == J['T7'][name]
    # the student really sees p^s[y_hat] of the example on the mixed crop
    ps = aux['ce_u'][0].neg().exp()
    assert (ps - torch.tensor(T8['ps_yhat'])).abs().max().item() < TOL
    assert abs(loss_sup.item() - T8['L_sup']) < TOL
    assert abs(loss_u.item() - T8['L_u'][name]) < TOL, (name, loss_u.item(), T8['L_u'][name])
    lam = 1.0
    assert abs((loss_sup + lam * loss_u).item() - T8['L'][name]) < TOL
    # the documented wrong normalisations differ
    sw = float(aux['w'].sum())
    if name == 'dawf':
        assert abs(loss_u.item() * T8['omega'] / sw - loss_u.item()) > 1e-3
        assert abs(loss_u.item() * T8['omega'] / 9 - loss_u.item()) > 1e-3


@pytest.mark.parametrize('name', ['fixed_0.95', 'fixed_0.80', 'dawf'])
def test_T08_no_gradient_where_w_is_zero(J, name):
    bu = _batch_omega8(J)
    _, loss_u, aux = mt_losses(LogitsIdentity(), LogitsIdentity(), labeled_example_batch(J), bu, _rule(J, name),
                               0.95, False, torch.device('cpu'))
    loss_u.backward()
    g = bu['img_s'].grad                                   # d L_u / d student logits (student = identity)
    # gradient of mixed sample-0 pixel (r, c): column 0 comes from sample 1 (box), columns 1-2 from sample 0
    gmix = torch.zeros(3, 3)
    for r in range(3):
        for c in range(3):
            gmix[r, c] = g[1, :, r, c].abs().sum() if c == 0 else g[0, :, r, c].abs().sum()
    w = torch.tensor(J['T7'][name], dtype=torch.float32)
    assert float(gmix[w == 0].abs().max()) == 0.0, (name, gmix)
    assert float(gmix[w == 1].min()) > 0.0, (name, gmix)
    if name == 'dawf':
        for (r, c) in ((0, 2), (1, 2), (2, 2)):
            assert float(gmix[r, c]) == 0.0
    # nothing reaches sample 1's own pixels (fully padding after mixing)
    assert float(g[1, :, :, 1:].abs().sum()) == 0.0
