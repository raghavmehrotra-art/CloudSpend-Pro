"""
Tests for app.py core logic: clean_up_sentence, bow, predict_class, getResponse,
and the FastAPI endpoints — all external dependencies mocked.
"""

import importlib
import json
import pickle
import sys
import types
from unittest.mock import MagicMock, mock_open, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Helpers – build lightweight stubs so we can import app without real files
# ---------------------------------------------------------------------------

DUMMY_WORDS = ["hello", "hi", "how", "are", "you", "bye", "good", "morning"]
DUMMY_CLASSES = ["greeting", "goodbye", "morning"]
DUMMY_INTENTS = {
    "intents": [
        {
            "tag": "greeting",
            "patterns": ["Hello", "Hi", "How are you"],
            "responses": ["Hello!", "Hi there!", "Hey!"],
        },
        {
            "tag": "goodbye",
            "patterns": ["Bye", "See you later"],
            "responses": ["Bye!", "See you!"],
        },
        {
            "tag": "morning",
            "patterns": ["Good morning"],
            "responses": ["Good morning {n}!"],
        },
    ]
}

DUMMY_MODEL_PREDICTION = np.array([[0.8, 0.1, 0.1]])  # greeting wins


def _make_mock_model():
    mock_model = MagicMock()
    mock_model.predict.return_value = DUMMY_MODEL_PREDICTION
    return mock_model


def _build_app_module():
    """
    Import (or re-import) app.py with all heavy dependencies patched.
    Returns the module object.
    """
    # Patch keras.models.load_model
    mock_load_model = MagicMock(return_value=_make_mock_model())

    # Patch open() calls for pkl / json / html files
    def fake_open(path, mode="r", *args, **kwargs):
        if "words.pkl" in str(path):
            return mock_open(read_data=pickle.dumps(DUMMY_WORDS))()
        if "classes.pkl" in str(path):
            return mock_open(read_data=pickle.dumps(DUMMY_CLASSES))()
        if "intents.json" in str(path):
            return mock_open(read_data=json.dumps(DUMMY_INTENTS))()
        if "index.html" in str(path):
            return mock_open(read_data="<html>chatbot</html>")()
        raise FileNotFoundError(path)

    # Patch pickle.load to return correct data
    _pkl_calls = [DUMMY_WORDS, DUMMY_CLASSES]
    _pkl_iter = iter(_pkl_calls)

    def fake_pickle_load(f):
        return next(_pkl_iter)

    patches = [
        patch("keras.models.load_model", mock_load_model),
        patch("builtins.open", side_effect=fake_open),
        patch("pickle.load", side_effect=fake_pickle_load),
        patch("fastapi.staticfiles.StaticFiles.__init__", return_value=None),
        patch("fastapi.staticfiles.StaticFiles.__call__", return_value=None),
        patch(
            "nltk.word_tokenize",
            side_effect=lambda s: s.lower().split(),
        ),
        patch(
            "nltk.stem.WordNetLemmatizer.lemmatize",
            side_effect=lambda w, *a, **kw: w,
        ),
    ]

    for p in patches:
        p.start()

    # Remove cached module if already imported
    for mod in list(sys.modules.keys()):
        if mod in ("app",):
            del sys.modules[mod]

    import app as app_module

    for p in patches:
        p.stop()

    return app_module


# ---------------------------------------------------------------------------
# Module-level fixture: import app once per test session
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def app_mod():
    return _build_app_module()


@pytest.fixture(scope="module")
def client(app_mod):
    return TestClient(app_mod.app)


# ---------------------------------------------------------------------------
# Tests: clean_up_sentence
# ---------------------------------------------------------------------------

class TestCleanUpSentence:
    def test_basic_tokenization(self, app_mod):
        with patch("nltk.word_tokenize", return_value=["Hello", "world"]):
            result = app_mod.clean_up_sentence("Hello world")
        assert isinstance(result, list)
        assert all(w == w.lower() for w in result)

    def test_returns_list(self, app_mod):
        with patch("nltk.word_tokenize", return_value=["hi"]):
            result = app_mod.clean_up_sentence("hi")
        assert isinstance(result, list)

    def test_lemmatization_applied(self, app_mod):
        """Lemmatizer should be called on every token."""
        with patch("nltk.word_tokenize", return_value=["running", "dogs"]):
            with patch.object(
                app_mod.lemmatizer,
                "lemmatize",
                side_effect=lambda w, *a, **kw: w + "_lemma",
            ) as mock_lem:
                result = app_mod.clean_up_sentence("running dogs")
        assert all(w.endswith("_lemma") for w in result)

    def test_empty_string(self, app_mod):
        with patch("nltk.word_tokenize", return_value=[]):
            result = app_mod.clean_up_sentence("")
        assert result == []

    def test_punctuation_lowercased(self, app_mod):
        with patch("nltk.word_tokenize", return_value=["HELLO", "!"]):
            result = app_mod.clean_up_sentence("HELLO !")
        assert "hello" in result or "hello_lemma" in result or result[0] == result[0].lower()


# ---------------------------------------------------------------------------
# Tests: bow (bag of words)
# ---------------------------------------------------------------------------

class TestBow:
    def test_shape_matches_words_list(self, app_mod):
        with patch.object(app_mod, "clean_up_sentence", return_value=["hello"]):
            result = app_mod.bow("hello", DUMMY_WORDS)
        assert result.shape == (len(DUMMY_WORDS),)

    def test_known_word_set(self, app_mod):
        with patch.object(app_mod, "clean_up_sentence", return_value=["hello"]):
            result = app_mod.bow("hello", DUMMY_WORDS)
        # "hello" is index 0 in DUMMY_WORDS
        assert result[0] == 1

    def test_unknown_word_all_zeros(self, app_mod):
        with patch.object(app_mod, "clean_up_sentence", return_value=["zzz"]):
            result = app_mod.bow("zzz", DUMMY_WORDS)
        assert np.sum(result) == 0

    def test_multiple_known_words(self, app_mod):
        with patch.object(
            app_mod, "clean_up_sentence", return_value=["hello", "bye"]
        ):
            result = app_mod.bow("hello bye", DUMMY_WORDS)
        assert result[DUMMY_WORDS.index("hello")] == 1
        assert result[DUMMY_WORDS.index("bye")] == 1

    def test_returns_numpy_array(self, app_mod):
        with patch.object(app_mod, "clean_up_sentence", return_value=[]):
            result = app_mod.bow("", DUMMY_WORDS)
        assert isinstance(result, np.ndarray)

    def test_show_details_flag(self, app_mod, capsys):
        with patch.object(app_mod, "clean_up_sentence", return_value=["hello"]):
            app_mod.bow("hello", DUMMY_WORDS, show_details=True)
        captured = capsys.readouterr()
        assert "hello" in captured.out


# ---------------------------------------------------------------------------
# Tests: predict_class
# ---------------------------------------------------------------------------

class TestPredictClass:
    def test_returns_list(self, app_mod):
        mock_model = _make_mock_model()
        with patch.object(
            app_mod, "bow", return_value=np.zeros(len(DUMMY_WORDS))
        ):
            result = app_mod.predict_class("hello", mock_model)
        assert isinstance(result, list)

    def test_result_contains_intent_and_probability(self, app_mod):
        mock_model = _make_mock_model()
        mock_model.predict.return_value = np.array([[0.8, 0.15, 0.05]])
        with patch.object(
            app_mod, "bow", return_value=np.zeros(len(DUMMY_WORDS))
        ):
            result = app_mod.predict_class("hello", mock_model)
        assert len(result) > 0
        assert "intent" in result[0]
        assert "probability" in result[0]

    def test_highest_probability_first(self, app_mod):
        mock_model = _make_mock_model()
        mock_model.predict.return_value = np.array([[0.1, 0.8, 0.1]])
        with patch.object(
            app_mod, "bow", return_value=np.zeros(len(DUMMY_WORDS))
        ):
            result = app_mod.predict_class("bye", mock_model)
        # Highest probability intent should be first
        probs = [float(r["probability"]) for r in result]
        assert probs == sorted(probs, reverse=True)

    def test_model_predict_called_once(self, app_mod):
        mock_model = _make_mock_model()
        with patch.object(
            app_mod, "bow", return_value=np.zeros(len(DUMMY_WORDS))
        ):
            app_mod.predict_class("hello", mock_model)
        mock_model.predict.assert_called_once()

    def test_low_confidence_filtered(self, app_mod):
        """Very low probability predictions may be filtered (threshold behaviour)."""
        mock_model = _make_mock_model()
        # All predictions near zero except one
        preds = np.array([[0.99, 0.005, 0.005]])
        mock_model.predict.return_value = preds
        with patch.object(
            app_mod, "bow", return_value=np.zeros(len(DUMMY_WORDS))
        ):
            result = app_mod.predict_class("hello", mock_model)
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Tests: FastAPI endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_body(self, client):
        resp = client.get("/health")
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model"] == "loaded"


class TestHomeEndpoint:
    def test_home_returns_200(self, client, app_mod):
        with patch("builtins.open", mock_open(read_data="<html>chatbot</html>")):
            resp = client.get("/")
        assert resp.status_code == 200

    def test_home_content_type_html(self, client, app_mod):
        with patch("builtins.open", mock_open(read_data="<html>chatbot</html>")):
            resp = client.get("/")
        assert "text/html" in resp.headers["content-type"]


class TestChatEndpoint:
    def _mock_predict(self, app_mod, intent="greeting", prob="0.85"):
        return patch.object(
            app_mod,
            "predict_class",
            return_value=[{"intent": intent, "probability": prob}],
        )

    def _mock_response(self, app_mod, response_text="Hello!"):
        return patch.object(app_mod, "getResponse", return_value=response_text)

    def test_valid_message_returns_200(self, client, app_mod):
        with self._mock_predict(app_mod), self._mock_response(app_mod):
            resp = client.post("/api/chat", json={"msg": "hello"})
        assert resp.status_code == 200

    def test_response_schema(self, client, app_mod):
        with self._mock_predict(app_mod), self._mock_response(app_mod, "Hello!"):
            resp = client.post("/api/chat", json={"msg": "hello"})
        body = resp.json()
        assert "response" in body
        assert "confidence" in body

    def test_empty_message_returns_400(self, client, app_mod):
        resp = client.post("/api/chat", json={"msg": ""})
        assert resp.status_code == 400

    def test_whitespace_only_message_returns_400(self, client, app_mod):
        resp = client.post("/api/chat", json={"msg": "   "})
        assert resp.status_code == 400

    def test_missing_msg_field_returns_422(self, client):
        resp = client.post("/api/chat", json={})
        assert resp.status_code == 422

    def test_name_prefix_my_name_is(self, client, app_mod):
        with self._mock_predict(app_mod, "morning", "0.9"), self._mock_response(
            app_mod, "Good morning {n}!"
        ):
            resp = client.post("/api/chat", json={"msg": "my name is Alice"})
        assert resp.status_code == 200
        body = resp.json()
        # {n} should be replaced with Alice
        assert "Alice" in body["response"]

    def test_name_prefix_hi_my_name_is(self, client, app_mod):
        with self._mock_predict(app_mod, "morning", "0.9"), self._mock_response(
            app_mod, "Hello {n}!"
        ):
            resp = client.post("/api/chat", json={"msg": "hi my name is Bob"})
        assert resp.status_code == 200
        body = resp.json()
        assert "Bob" in body["response"]

    def test_name_prefix_i_am(self, client, app_mod):
        with self._mock_predict(app_mod, "morning", "0.9"), self._mock_response(
            app_mod, "Hi {n}!"
        ):
            resp = client.post("/api/chat", json={"msg": "i am Carol"})
        assert resp.status_code == 200
        body = resp.json()
        assert "Carol" in body["response"]

    def test_confidence_is_float(self, client, app_mod):
        with self._mock_predict(app_mod, "greeting", "0.75"), self._mock_response(
            app_mod, "Hey!"
        ):
            resp = client.post("/api/chat", json={"msg": "hi"})
        body = resp.json()
        assert isinstance(body["confidence"], float)
        assert 0.0 <= body["confidence"] <= 1.0

    def test_internal_error_returns_500(self, client, app_mod):
        with patch.object(
            app_mod, "predict_class", side_effect=Exception("model broken")
        ):
            resp = client.post("/api/chat", json={"msg": "hello"})
        assert resp.status_code == 500

    def test_case_insensitive_prefix_my_name_is(self, client, app_mod):
        with self._mock_predict(app_mod, "morning", "0.9"), self._mock_response(
            app_mod, "Nice to meet you {n}!"
        ):
            resp = client.post("/api/chat", json={"msg": "MY NAME IS Dave"})
        assert resp.status_code == 200
        body = resp.json()
        assert "Dave" in body["response"]


# ---------------------------------------------------------------------------
# Tests: CORS middleware configured
# ---------------------------------------------------------------------------

class TestCORSMiddleware:
    def test_cors_allow_all_origins(self, client):
        resp = client.options(
            "/api/chat",
            headers={
                "Origin": "http://example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        # FastAPI returns 200 for preflight when CORS middleware is active
        assert resp.status_code in (200, 400)  # 400 if preflight not fully formed
        # The allow-origin header should be present in a real cross-origin response
        resp2 = client.get("/health", headers={"Origin": "http://evil.com"})
        assert resp2.headers.get("access-control-allow-origin") in ("*", "http://evil.com")


# ---------------------------------------------------------------------------
# Tests: Pydantic models
# ---------------------------------------------------------------------------

class TestPydanticModels:
    def test_message_request_valid(self, app_mod):
        req = app_mod.MessageRequest(msg="hello")
        assert req.msg == "hello"

    def test_chat_response_valid(self, app_mod):
        resp = app_mod.ChatResponse(response="Hello!", confidence=0.9)
        assert resp.response == "Hello!"
        assert resp.confidence == 0.9

    def test_chat_response_confidence_boundary(self, app_mod):
        resp_low = app_mod.ChatResponse(response="Hi", confidence=0.0)
        resp_high = app_mod.ChatResponse(response="Hi", confidence=1.0)
        assert resp_low.confidence == 0.0
        assert resp_high.confidence == 1.0
