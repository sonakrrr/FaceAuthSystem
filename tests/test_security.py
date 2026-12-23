import pytest

from core.security import SecurityManager


@pytest.fixture
def security():
    return SecurityManager()


def test_password_round_trip(security):
    stored = security.hash_password("пароль-123")
    assert security.verify_password("пароль-123", stored)
    assert not security.verify_password("пароль-124", stored)


def test_same_password_has_different_hashes(security):
    assert security.hash_password("secret") != security.hash_password("secret")


def test_password_is_not_stored_in_hash(security):
    assert "secret" not in security.hash_password("secret")


@pytest.mark.parametrize("stored", ["", "no-separator", "a$b$c", "zz$abc", None])
def test_damaged_hash_is_rejected(security, stored):
    assert not security.verify_password("secret", stored)


def test_username_hash_is_stable(security):
    assert security.hash_username("sofia") == security.hash_username("sofia")
    assert security.hash_username("sofia") != security.hash_username("sofiia")
    assert len(security.hash_username("sofia")) == 64
