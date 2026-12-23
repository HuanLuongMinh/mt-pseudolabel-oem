"""T13 - diagnostics on the example: four zones (boundary 0.95) and E1 / E2 at the three thresholds."""
import pytest
import torch

from mt_dawf.diag import DiagAccumulator, diag_metrics

TOL = 1e-6


def _data(J):
    return (torch.tensor(J['T6']['mix_k'], dtype=torch.float32), torch.tensor(J['T6']['mix_y']),
            torch.tensor(J['T13']['gt']))


def _thr(J, name):
    return J['T4']['t'] if name == 'dawf' else float(name.split('_')[1])


@pytest.mark.parametrize('name', ['fixed_0.95', 'fixed_0.80', 'dawf'])
def test_T13_zones_and_E1_E2(J, name):
    k, y, gt = _data(J)
    r = diag_metrics(k, y, gt, _thr(J, name), nclass=J['C'])
    T = J['T13']
    assert (r['n_conf_right'], r['n_zone1'], r['n_zone2'], r['n_zone3']) == (
        T['conf_right'], T['zone1'], T['zone2'], T['zone3'])
    assert r['n_valid'] == J['T8']['omega']
    assert abs(r['E1'] - T['E1'][name]) < TOL, (name, r['E1'])
    assert abs(r['E2'] - T['E2'][name]) < TOL, (name, r['E2'])
    assert abs(r['zone_unconf_right'] - T['zone1'] / J['T8']['omega']) < TOL


def test_T13_accumulator_three_thresholds_at_once(J):
    k, y, gt = _data(J)
    names = ['fixed_0.95', 'fixed_0.80', 'dawf']
    acc = DiagAccumulator({n: _thr(J, n) for n in names}, nclass=J['C'])
    acc.add(k, y, gt)
    r = acc.result()
    for n in names:
        assert abs(r['E1_%s' % n] - J['T13']['E1'][n]) < TOL
        assert abs(r['E2_%s' % n] - J['T13']['E2'][n]) < TOL
        used = J['T7'][n]
        assert abs(r['frac_used_%s' % n] - sum(map(sum, used)) / J['T8']['omega']) < TOL
