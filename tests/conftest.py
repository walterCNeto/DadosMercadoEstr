import pytest

from sintetico import criar_raiz


@pytest.fixture(scope="session")
def raiz_sintetica(tmp_path_factory):
    """DME_HOME temporário com todos os parquets sintéticos (só leitura)."""
    return criar_raiz(tmp_path_factory.mktemp("dme") / "raiz")
