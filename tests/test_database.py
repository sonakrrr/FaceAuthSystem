import numpy as np

from database.db_manager import DatabaseManager


def test_saved_embedding_is_returned_unchanged(db):
    embedding = np.linspace(0, 1, 20, dtype=np.float32)
    assert db.save_user("Sofia", embedding)
    restored = db.get_user("Sofia")
    np.testing.assert_array_equal(restored, embedding)
    assert restored.dtype == np.float32


def test_name_ignores_case_and_spaces(db):
    db.save_user("Sofia", np.ones(20))
    assert db.user_exists("  SOFIA ")
    assert not db.save_user("sofia", np.zeros(20))
    np.testing.assert_array_equal(db.get_user("Sofia"), np.ones(20))


def test_unknown_user(db):
    assert db.get_user("nobody") is None
    assert not db.user_exists("nobody")
    assert not db.delete_user("nobody")


def test_delete_user(db):
    db.save_user("Sofia", np.ones(20))
    assert db.delete_user("Sofia")
    assert not db.user_exists("Sofia")


def test_sql_in_name_is_treated_as_text(db):
    name = "x'); DROP TABLE Users; --"
    assert db.save_user(name, np.ones(20))
    assert db.user_exists(name)
    assert [user["display_name"] for user in db.get_all_users()] == [name]


def test_auth_log_is_filtered_by_user(db):
    db.log_auth_attempt("Sofia", True, 0.21, 0.99)
    db.log_auth_attempt("Sofia", False)
    db.log_auth_attempt("Other", True, 0.30, 0.98)
    log = db.get_auth_log("Sofia")
    assert len(log) == 2
    assert sorted(entry["success"] for entry in log) == [False, True]
    assert len(db.get_auth_log()) == 3
    assert len(db.get_auth_log(limit=1)) == 1


def test_last_login_counts_only_success(db):
    db.log_auth_attempt("Sofia", False)
    assert db.get_last_login("Sofia") is None
    db.log_auth_attempt("Sofia", True, 0.2, 0.99)
    assert db.get_last_login("Sofia")["success"]


def test_data_survives_reconnect(tmp_path):
    path = str(tmp_path / "persistent.db")
    first = DatabaseManager(path)
    first.save_user("Sofia", np.ones(20))
    first.close()
    second = DatabaseManager(path)
    assert second.user_exists("Sofia")
    second.close()
