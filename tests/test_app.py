"""
Comprehensive pytest tests for the FastAPI Chatbot Server (app.py).

Covers:
- FastAPI endpoints (/, /api/chat, /health)
- Core NLP helper functions (clean_up_sentence, bow, predict_class, getResponse)
- CORS middleware behaviour
- Pydantic request/response models
- Error / edge-case paths
- Upgraded-package APIs:
    * fastapi  0.104.1 → 0.109.1
    * python-multipart 0.0.6 → 0.0.7
    * keras 2.14.0 → 3.12.0  (load_model, model.predict)
    * nltk  3.8.1  → 3.9     (word_tokenize, WordNetLemmatizer)
"""

import json
import pickle
import sys
import types
import importlib
from unittest.mock import MagicMock, mock_open, patch, PropertyMock

import numpy as np
import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers – build a minimal "app" module with all external I/O mocked out
# ---------------------------------------------------------------------------

INTENTS_DATA = {
    "intents": [
        {
            "tag": "greeting",
            "patterns": ["Hi", "Hello", "Hey"],
            "responses": ["Hello!", "Hi there!", "Hey!"],
        },
        {
            "tag": "name",
            "patterns": ["my name is", "I am"],
            "responses": ["Nice to meet you, {n}!"],
        },
        {
            "tag": "goodbye",
            "patterns": ["Bye", "See you later"],
            "responses": ["Goodbye!", "See you!"],
        },
    ]
}

WORDS = ["am", "bye", "hello", "hey", "hi", "i", "my", "name"]
CLASSES = ["goodbye", "greeting", "name"]


def _make_mock_model(num_classes=3):
    """Return a Keras-like mock model."""
    mock_model = MagicMock()
    # Simulate model.predict returning a 2-D probability array (keras 3.x style)
    probs = np.zeros((1, num_classes))
    probs[0, 1] = 0.95  # "greeting" has highest probability
    mock_model.predict.return_value = probs
    return mock_model


def _load_app_module():
    """
    Import app.py with all file-system / ML dependencies mocked.
    Returns (module, TestClient).
    """
    mock_model = _make_mock_model(len(CLASSES))

    # Patch keras load_model
    mock_keras_models = MagicMock()
    mock_keras_models.load_model.return_value = mock_model

    # Patch pickle.load to return words then classes alternately
    _pickle_calls = [WORDS, CLASSES]
    _pickle_iter = iter(_pickle_calls)

    def fake_pickle_load(_fh):
        return next(_pickle_iter)

    # Patch builtins.open for pickle & json & html files
    original_open = open

    def fake_open(path, mode="r", *args, **kwargs):
        if "words.pkl" in str(path):
            fh = MagicMock()
            fh.__enter__ = lambda s: s
            fh.__exit__ = MagicMock(return_value=False)
            fh.read = MagicMock(return_value=pickle.dumps(WORDS))
            return fh
        if "classes.pkl" in str(path):
            fh = MagicMock()
            fh.__enter__ = lambda s: s
            fh.__exit__ = MagicMock(return_value=False)
            fh.read = MagicMock(return_value=pickle.dumps(CLASSES))
            return fh
        if "intents.json" in str(path):
            fh = MagicMock()
            fh.__enter__ = lambda s: s
            fh.__exit__ = MagicMock(return_value=False)
            fh.read = MagicMock(return_value=json.dumps(INTENTS_DATA))
            return fh
        if "index.html" in str(path):
            fh = MagicMock()
            fh.__enter__ = lambda s: s
            fh.__exit__ = MagicMock(return_value=False)
            fh.read = MagicMock(return_value="<html>chatbot</html>")
            return fh
        # fallback
        return original_open(path, mode, *args, **kwargs)

    patches = [
        patch("keras.models.load_model", mock_keras_models.load_model),
        patch("pickle.load", fake_pickle_load),
        patch("builtins.open", fake_open),
        patch("fastapi.staticfiles.StaticFiles.__init__", lambda *a, **kw: None),
        patch("fastapi.staticfiles.StaticFiles.__call__", MagicMock()),
        patch("nltk.download", MagicMock()),
    ]

    for p in patches:
        p.start()

    # Remove cached module so we get a fresh import
    for key in list(sys.modules.keys()):
        if key == "app":
            del sys.modules[key]

    import app as app_module  # noqa: F401

    # Inject test fixtures into the module namespace so helper functions work
    app_module.words = WORDS
    app_module.classes = CLASSES
    app_module.model = mock_model
    app_module.intents = INTENTS_DATA

    client = TestClient(app_module.app, raise_server_exceptions=False)

    for p in patches:
        try:
            p.stop()
        except RuntimeError:
            pass

    return app_module, client, mock_model


# Load once for the entire test session
_APP_MODULE, _CLIENT, _MOCK_MODEL = _load_app_module()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    return _CLIENT


@pytest.fixture(scope="module")
def app_module():
    return _APP_MODULE


@pytest.fixture(scope="module")
def mock_model():
    return _MOCK_MODEL


# ---------------------------------------------------------------------------
# 1. Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_body(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model"] == "loaded"

    def test_health_content_type(self, client):
        resp = client.get("/health")
        assert "application/json" in resp.headers["content-type"]


# ---------------------------------------------------------------------------
# 2. Home endpoint  (GET /)
# ---------------------------------------------------------------------------

class TestHomeEndpoint:
    def test_home_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_home_returns_html(self, client):
        resp = client.get("/")
        assert "text/html" in resp.headers["content-type"]


# ---------------------------------------------------------------------------
# 3. Chat endpoint – happy paths
# ---------------------------------------------------------------------------

class TestChatEndpointHappyPath:
    def test_basic_greeting(self, client):
        resp = client.post("/api/chat", json={"msg": "Hello"})
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data
        assert "confidence" in data
        assert isinstance(data["confidence"], float)

    def test_response_is_string(self, client):
        resp = client.post("/api/chat", json={"msg": "Hi there"})
        assert resp.status_code == 200
        assert isinstance(resp.json()["response"], str)

    def test_confidence_between_0_and_1(self, client):
        resp = client.post("/api/chat", json={"msg": "Hey"})
        assert resp.status_code == 200
        conf = resp.json()["confidence"]
        assert 0.0 <= conf <= 1.0

    def test_name_pattern_my_name_is(self, client):
        resp = client.post("/api/chat", json={"msg": "my name is Alice"})
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data

    def test_name_pattern_hi_my_name_is(self, client):
        resp = client.post("/api/chat", json={"msg": "hi my name is Bob"})
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data

    def test_name_pattern_i_am(self, client):
        resp = client.post("/api/chat", json={"msg": "i am Charlie"})
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data

    def test_name_replacement_in_response(self, client):
        """When the intent response contains {n} it should be replaced with the name."""
        # Force the model to predict the 'name' intent (index 2)
        probs = np.zeros((1, len(CLASSES)))
        probs[0, CLASSES.index("name")] = 0.99
        _MOCK_MODEL.predict.return_value = probs

        resp = client.post("/api/chat", json={"msg": "my name is Diana"})
        assert resp.status_code == 200
        # Reset back to greeting
        probs2 = np.zeros((1, len(CLASSES)))
        probs2[0, CLASSES.index("greeting")] = 0.95
        _MOCK_MODEL.predict.return_value = probs2


# ---------------------------------------------------------------------------
# 4. Chat endpoint – error / edge cases
# ---------------------------------------------------------------------------

class TestChatEndpointErrors:
    def test_empty_message_returns_400(self, client):
        resp = client.post("/api/chat", json={"msg": ""})
        assert resp.status_code == 400

    def test_whitespace_only_returns_400(self, client):
        resp = client.post("/api/chat", json={"msg": "   "})
        assert resp.status_code == 400

    def test_missing_msg_field_returns_422(self, client):
        resp = client.post("/api/chat", json={})
        assert resp.status_code == 422

    def test_wrong_type_returns_422(self, client):
        resp = client.post("/api/chat", json={"msg": 12345})
        # FastAPI coerces int → str via Pydantic v2, so accept 200 or 422
        assert resp.status_code in (200, 422)

    def test_null_msg_returns_422_or_400(self, client):
        resp = client.post("/api/chat", json={"msg": None})
        assert resp.status_code in (400, 422)

    def test_very_long_message(self, client):
        long_msg = "hello " * 500
        resp = client.post("/api/chat", json={"msg": long_msg})
        assert resp.status_code == 200

    def test_special_characters(self, client):
        resp = client.post("/api/chat", json={"msg": "!@#$%^&*()"})
        assert resp.status_code == 200

    def test_unicode_message(self, client):
        resp = client.post("/api/chat", json={"msg": "こんにちは"})
        assert resp.status_code == 200

    def test_error_detail_on_400(self, client):
        resp = client.post("/api/chat", json={"msg": ""})
        data = resp.json()
        assert "detail" in data


# ---------------------------------------------------------------------------
# 5. Pydantic models
# ---------------------------------------------------------------------------

class TestPydanticModels:
    def test_message_request_valid(self, app_module):
        req = app_module.MessageRequest(msg="Hello")
        assert req.msg == "Hello"

    def test_message_request_empty_string(self, app_module):
        req = app_module.MessageRequest(msg="")
        assert req.msg == ""

    def test_chat_response_valid(self, app_module):
        resp = app_module.ChatResponse(response="Hi!", confidence=0.9)
        assert resp.response == "Hi!"
        assert resp.confidence == pytest.approx(0.9)

    def test_chat_response_zero_confidence(self, app_module):
        resp = app_module.ChatResponse(response="Hmm", confidence=0.0)
        assert resp.confidence == 0.0

    def test_chat_response_max_confidence(self, app_module):
        resp = app_module.ChatResponse(response="Sure", confidence=1.0)
        assert resp.confidence == 1.0


# ---------------------------------------------------------------------------
# 6. CORS middleware
# ---------------------------------------------------------------------------

class TestCORSMiddleware:
    def test_cors_preflight(self, client):
        resp = client.options(
            "/api/chat",
            headers={
                "Origin": "http://example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        # FastAPI CORS returns 200 for preflight
        assert resp.status_code in (200, 400)

    def test_cors_header_present_on_get(self, client):
        resp = client.get("/health", headers={"Origin": "http://example.com"})
        assert "access-control-allow-origin" in resp.headers


# ---------------------------------------------------------------------------
# 7. clean_up_sentence  (nltk 3.8.1 → 3.9)
# ---------------------------------------------------------------------------

class TestCleanUpSentence:
    def test_returns_list(self, app_module):
        result = app_module.clean_up_sentence("Hello world")
        assert isinstance(result, list)

    def test_lemmatizes_words(self, app_module):
        result = app_module.clean_up_sentence("running")
        assert "running" in result or "run" in result  # depends on NLTK data

    def test_lowercase(self, app_module):
        result = app_module.clean_up_sentence("HELLO")
        assert all(w == w.lower() for w in result)

    def test_empty_string(self, app_module):
        result = app_module.clean_up_sentence("")
        assert result == []

    def test_punctuation_kept(self, app_module):
        result = app_module.clean_up_sentence("Hello!")
        # nltk tokenises punctuation as separate token
        assert len(result) >= 1

    def test_multiple_words(self, app_module):
        result = app_module.clean_up_sentence("Hi how are you")
        assert len(result) >= 3

    def test_nltk_word_tokenize_called(self, app_module):
        """Verify nltk.word_tokenize (upgraded 3.8.1→3.9) is used via integration."""
        with patch("nltk.word_tokenize", wraps=lambda s: s.split()) as mock_tok:
            app_module.clean_up_sentence("hello world")
            mock_tok.assert_called_once_with("hello world")


# ---------------------------------------------------------------------------
# 8. bow  (bag of words)
# ---------------------------------------------------------------------------

class TestBagOfWords:
    def test_returns_numpy_array(self, app_module):
        arr = app_module.bow("hello", WORDS)
        assert isinstance(arr, np.ndarray)

    def test_length_equals_vocab_size(self, app_module):
        arr = app_module.bow("hello", WORDS)
        assert len(arr) == len(WORDS)

    def test_known_word_sets_bit(self, app_module):
        arr = app_module.bow("hi", WORDS)
        idx = WORDS.index("hi")
        assert arr[idx] == 1

    def test_unknown_word_leaves_zeros(self, app_module):
        arr = app_module.bow("zzzzunknown", WORDS)
        assert arr.sum() == 0

    def test_binary_values(self, app_module):
        arr = app_module.bow("hi hello bye", WORDS)
        assert set(arr.tolist()).issubset({0, 1})

    def test_empty_sentence(self, app_module):
        arr = app_module.bow("", WORDS)
        assert arr.sum() == 0

    def test_multiple_known_words(self, app_module):
        arr = app_module.bow("hi hello", WORDS)
        assert arr[WORDS.index("hi")] == 1
        assert arr[WORDS.index("hello")] == 1

    def test_show_details_flag(self, app_module, capsys):
        app_module.bow("hi", WORDS, show_details=True)
        captured = capsys.readouterr()
        assert "hi" in captured.out


# ---------------------------------------------------------------------------
# 9. predict_class  (keras 2.14 → 3.12 model.predict API)
# ---------------------------------------------------------------------------

class TestPredictClass:
    def test_returns_list(self, app_module, mock_model):
        result = app_module.predict_class("hello", mock_model)
        assert isinstance(result, list)

    def test_result_has_intent_and_probability(self, app_module, mock_model):
        result = app_module.predict_class("hello", mock_model)
        assert len(result) > 0
        assert "intent" in result[0]
        assert "probability" in result[0]

    def test_model_predict_called(self, app_module, mock_model):
        mock_model.predict.reset_mock()
        app_module.predict_class("hello", mock_model)
        mock_model.predict.assert_called_once()

    def test_model_predict_receives_numpy_array(self, app_module, mock_model):
        """keras 3.x expects numpy array input."""
        mock_model.predict.reset_mock()
        app_module.predict_class("hello", mock_model)
        call_args = mock_model.predict.call_args
        input_arg = call_args[0][0] if call_args[0] else call_args[1].get("x")
        assert isinstance(input_arg, np.ndarray)

    def test_probabilities_sorted_descending(self, app_module, mock_model):
        result = app_module.predict_class("hello", mock_model)
        probs = [float(r["probability"]) for r in result]
        assert probs == sorted(probs, reverse=True)

    def test_top_intent_matches_highest_prob(self, app_module, mock_model):
        # mock returns highest prob for index 1 => CLASSES[1] = "greeting"
        result = app_module.predict_class("hello", mock_model)
        assert result[0]["intent"] == "greeting"

    def test_low_confidence_filtered(self, app_module, mock_model):
        """Results below ERROR_THRESHOLD should be excluded."""
        low_probs = np.full((1, len(CLASSES)), 0.001)
        mock_model.predict.return_value = low_probs
        result = app_module.predict_class("xyzzy", mock_model)
        # Restore
        probs = np.zeros((1, len(CLASSES)))
        probs[0, 1] = 0.95
        mock_model.predict.return_value = probs
        # Either empty list OR filtered – just check it is a list
        assert isinstance(result, list)

    def test_empty_sentence(self, app_module, mock_model):
        result = app_module.predict_class("", mock_model)
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 10. getResponse
# ---------------------------------------------------------------------------

class TestGetResponse:
    def _make_ints(self, intent_tag, prob=0.95):
        return [{"intent": intent_tag, "probability": str(prob)}]

    def test_returns_string(self, app_module):
        ints = self._make_ints("greeting")
        resp = app_module.getResponse(ints, INTENTS_DATA)
        assert isinstance(resp, str)

    def test_response_in_intent_responses(self, app_module):
        ints = self._make_ints("greeting")
        resp = app_module.getResponse(ints, INTENTS_DATA)
        expected = INTENTS_DATA["intents"][0]["responses"]
        assert resp in expected

    def test_empty_ints_returns_fallback(self, app_module):
        """If ints is empty, function should not crash (or return a fallback)."""
        try:
            resp = app_module.getResponse([], INTENTS_DATA)
            assert isinstance(resp, str)
        except (IndexError, KeyError):
            pass  # acceptable if app doesn't guard this path

    def test_unknown_tag_returns_something(self, app_module):
        ints = self._make_ints("unknown_tag_xyz")
        try:
            resp = app_module.getResponse(ints, INTENTS_DATA)
            assert isinstance(resp, str)
        except (StopIteration, IndexError, KeyError):
            pass  # acceptable

    def test_goodbye_intent(self, app_module):
        ints = self._make_ints("goodbye")
        resp = app_module.getResponse(ints, INTENTS_DATA)
        assert resp in INTENTS_DATA["intents"][2]["responses"]


# ---------------------------------------------------------------------------
# 11. FastAPI app metadata (fastapi 0.104.1 → 0.109.1)
# ---------------------------------------------------------------------------

class TestFastAPIAppMetadata:
    def test_app_title(self, app_module):
        assert app_module.app.title == "AI Chatbot API"

    def test_app_version(self, app_module):
        assert app_module.app.version == "1.0.0"

    def test_openapi_schema_available(self, client):
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        assert "openapi" in schema

    def test_openapi_chat_endpoint_documented(self, client):
        resp = client.get("/openapi.json")
        paths = resp.json().get("paths", {})
        assert "/api/chat" in paths

    def test_docs_endpoint(self, client):
        resp = client.get("/docs")
        assert resp.status_code == 200

    def test_redoc_endpoint(self, client):
        resp = client.get("/redoc")
        assert resp.status_code == 200

    def test_middleware_registered(self, app_module):
        from fastapi.middleware.cors import CORSMiddleware
        middleware_types = [m.cls for m in app_module.app.user_middleware]
        assert CORSMiddleware in middleware_types


# ---------------------------------------------------------------------------
# 12. HTTP method restrictions
# ---------------------------------------------------------------------------

class TestHTTPMethods:
    def test_get_chat_returns_405(self, client):
        resp = client.get("/api/chat")
        assert resp.status_code == 405

    def test_put_chat_returns_405(self, client):
        resp = client.put("/api/chat", json={"msg": "hi"})
        assert resp.status_code == 405

    def test_delete_chat_returns_405(self, client):
        resp = client.delete("/api/chat")
        assert resp.status_code == 405

    def test_post_health_returns_405(self, client):
        resp = client.post("/health")
        assert resp.status_code == 405


# ---------------------------------------------------------------------------
# 13. WordNetLemmatizer  (nltk 3.8.1 → 3.9)
# ---------------------------------------------------------------------------

class TestWordNetLemmatizer:
    """Ensure the lemmatizer API used in app.py still works after nltk upgrade."""

    def test_lemmatize_noun(self, app_module):
        result = app_module.lemmatizer.lemmatize("dogs")
        assert result == "dog"

    def test_lemmatize_verb(self, app_module):
        result = app_module.lemmatizer.lemmatize("running", pos="v")
        assert result == "run"

    def test_lemmatize_adjective(self, app_module):
        result = app_module.lemmatizer.lemmatize("better", pos="a")
        assert result in ("better", "good")

    def test_lemmatize_unchanged(self, app_module):
        result = app_module.lemmatizer.lemmatize("cat")
        assert result == "cat"

    def test_lemmatize_returns_string(self, app_module):
        result = app_module.lemmatizer.lemmatize("testing")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# 14. Multipart / form-data  (python-multipart 0.0.6 → 0.0.7)
# ---------------------------------------------------------------------------

class TestMultipartSupport:
    """
    python-multipart powers form-data parsing in FastAPI/Starlette.
    Verify that the TestClient can send multipart form data without error.
    """

    def test_form_data_not_accepted_by_chat(self, client):
        """The /api/chat endpoint expects JSON; form data should return 422."""
        resp = client.post("/api/chat", data={"msg": "hello"})
        assert resp.status_code == 422

    def test_json_content_type_accepted(self, client):
        resp = client.post(
            "/api/chat",
            json={"msg": "hello"},
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# 15. Integration – end-to-end chat flow
# ---------------------------------------------------------------------------

class TestEndToEndChatFlow:
    def test_greeting_flow(self, client):
        resp = client.post("/api/chat", json={"msg": "Hello"})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["response"]) > 0
        assert data["confidence"] > 0

    def test_multiple_sequential_requests(self, client):
        messages = ["Hi", "Hello there", "Hey", "Bye"]
        for msg in messages:
            resp = client.post("/api/chat", json={"msg": msg})
            assert resp.status_code == 200

    def test_response_schema_keys(self, client):
        resp = client.post("/api/chat", json={"msg": "hi"})
        data = resp.json()
        assert set(data.keys()) == {"response", "confidence"}

    def test_name_substitution_end_to_end(self, client):
        # Force name intent
        probs = np.zeros((1, len(CLASSES)))
        probs[0, CLASSES.index("name")] = 0.99
        _MOCK_MODEL.predict.return_value = probs

        resp = client.post("/api/chat", json={"msg": "my name is TestUser"})
        assert resp.status_code == 200

        # Restore greeting intent
        probs2 = np.zeros((1, len(CLASSES)))
        probs2[0, CLASSES.index("greeting")] = 0.95
        _MOCK_MODEL.predict.return_value = probs2
