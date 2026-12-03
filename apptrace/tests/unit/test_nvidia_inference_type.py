"""Unit tests for NVIDIA NIM detection in the OpenAI metamodel.

OpenAI SDK clients pointed at the NVIDIA hosted endpoint
(https://integrate.api.nvidia.com/v1) should be typed as ``inference.nvidia``,
while any other custom base URL (for example a self-hosted NIM) keeps the
default ``inference.openai``. These tests build clients locally and never
reach the network.
"""
import unittest

from openai import AsyncOpenAI, AzureOpenAI, OpenAI

from monocle_apptrace.instrumentation.common.constants import PROVIDER_BASE_URLS
from monocle_apptrace.instrumentation.metamodel.openai import _helper
from monocle_apptrace.instrumentation.metamodel.openai.entities.inference import (
    CLIENT_ENTITY_MAP,
    INFERENCE,
)

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def _instance(client):
    """The wrapped object the instrumentation sees: the chat completions resource."""
    return client.chat.completions


def _entity_type(instance):
    """Evaluate the span's entity.1.type accessor the way the span processor does."""
    type_accessor = INFERENCE["attributes"][0][0]
    assert type_accessor["attribute"] == "type"
    return type_accessor["accessor"]({"instance": instance})


class TestNvidiaInferenceType(unittest.TestCase):

    def test_url_map_has_nvidia_entry(self):
        self.assertEqual(_helper.URL_MAP.get("integrate.api.nvidia.com"), "nvidia")
        self.assertEqual(CLIENT_ENTITY_MAP.get("nvidia"), "inference.nvidia")
        self.assertEqual(PROVIDER_BASE_URLS.get("nvidia"), NVIDIA_BASE_URL)

    def test_sync_client_with_nvidia_base_url(self):
        client = OpenAI(api_key="test-key", base_url=NVIDIA_BASE_URL)
        self.assertEqual(_helper.get_inference_type(_instance(client)), "nvidia")
        self.assertEqual(_entity_type(_instance(client)), "inference.nvidia")

    def test_async_client_with_nvidia_base_url(self):
        client = AsyncOpenAI(api_key="test-key", base_url=NVIDIA_BASE_URL)
        self.assertEqual(_helper.get_inference_type(_instance(client)), "nvidia")
        self.assertEqual(_entity_type(_instance(client)), "inference.nvidia")

    def test_nvidia_base_url_with_trailing_slash(self):
        client = OpenAI(api_key="test-key", base_url=NVIDIA_BASE_URL + "/")
        self.assertEqual(_helper.get_inference_type(_instance(client)), "nvidia")

    def test_self_hosted_nim_stays_openai(self):
        client = OpenAI(api_key="test-key", base_url="http://localhost:8000/v1")
        self.assertEqual(_helper.get_inference_type(_instance(client)), "openai")
        self.assertEqual(_entity_type(_instance(client)), "inference.openai")

    def test_default_openai_client_stays_openai(self):
        client = OpenAI(api_key="test-key")
        self.assertEqual(_helper.get_inference_type(_instance(client)), "openai")

    def test_deepseek_detection_unchanged(self):
        client = OpenAI(api_key="test-key", base_url="https://api.deepseek.com")
        self.assertEqual(_helper.get_inference_type(_instance(client)), "deepseek")

    def test_azure_openai_detection_unchanged(self):
        client = AzureOpenAI(
            api_key="test-key",
            api_version="2024-02-01",
            azure_endpoint="https://example.openai.azure.com",
        )
        self.assertEqual(_helper.get_inference_type(_instance(client)), "azure_openai")


if __name__ == "__main__":
    unittest.main()
