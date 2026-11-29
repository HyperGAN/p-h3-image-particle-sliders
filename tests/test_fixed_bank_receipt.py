import hashlib
import json

import pytest

from ph3_sliders.cli import main


BANK_RATES = ['--lr', '0.004', '--d-lr-mult', '4.5', '--prior-lr-mult', '7.499999999999999']
ENTRY = dict(schema='Root-PH3-GPU0-bank32-actual-preparation-v1', accepted=True, phase='cell1')


def test_bank_check_revalidates_receipt_before_reporting_bound(tmp_path, capsys):
    entry = tmp_path / 'entry.json'
    entry.write_text(json.dumps(ENTRY))
    digest = hashlib.sha256(entry.read_bytes()).hexdigest()
    assert main(['bank-config', *BANK_RATES, '--prepared-entry', str(entry),
                 '--prepared-entry-sha256', digest]) == 0
    request = tmp_path / 'plan.json'
    request.write_text(capsys.readouterr().out)
    assert main(['bank-check', '--config', str(request)]) == 0
    assert json.loads(capsys.readouterr().out)['Root_prepared_receipt_bound'] is True

    entry.write_text(entry.read_text().replace('cell1', 'cell2'))
    assert main(['bank-check', '--config', str(request)]) == 2
    assert not capsys.readouterr().out
    entry.unlink()
    assert main(['bank-check', '--config', str(request)]) == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize('changes', [dict(schema='unrelated'), dict(phase='cell2'), dict(accepted=False)])
def test_bank_config_refuses_other_receipts(tmp_path, capsys, changes):
    entry = tmp_path / 'entry.json'
    entry.write_text(json.dumps(ENTRY | changes))
    assert main(['bank-config', *BANK_RATES, '--prepared-entry', str(entry),
                 '--prepared-entry-sha256', hashlib.sha256(entry.read_bytes()).hexdigest()]) == 2
    assert not capsys.readouterr().out


def test_bank_check_allows_unbound_plan(tmp_path, capsys):
    assert main(['bank-config', *BANK_RATES]) == 0
    request = tmp_path / 'plan.json'
    request.write_text(capsys.readouterr().out)
    assert main(['bank-check', '--config', str(request)]) == 0
    assert json.loads(capsys.readouterr().out)['Root_prepared_receipt_bound'] is False
