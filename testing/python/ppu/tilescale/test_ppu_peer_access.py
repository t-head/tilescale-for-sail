from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from tilescale.ppu import ipc


@pytest.mark.parametrize("already_enabled", [False, True])
def test_peer_access_releases_only_its_own_mapping_on_error(monkeypatch, already_enabled):
    runtime = Mock()
    runtime.hggcDeviceEnablePeerAccess.return_value = int(already_enabled)
    runtime.hggcGetErrorName.return_value = b"hggcErrorPeerAccessAlreadyEnabled"
    runtime.hggcDeviceDisablePeerAccess.return_value = 0
    monkeypatch.setattr(ipc.torch.cuda, "device", lambda reader: nullcontext())
    synchronize = Mock()
    monkeypatch.setattr(ipc.torch.cuda, "synchronize", synchronize)

    with pytest.raises(ValueError, match="reader failed"), ipc.peer_access(runtime, reader=1, owner=0):
        raise ValueError("reader failed")

    synchronize.assert_called_once_with(1)
    if already_enabled:
        runtime.hggcGetLastError.assert_called_once_with()
        runtime.hggcDeviceDisablePeerAccess.assert_not_called()
    else:
        runtime.hggcDeviceDisablePeerAccess.assert_called_once_with(0)
