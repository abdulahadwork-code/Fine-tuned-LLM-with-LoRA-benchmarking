from types import SimpleNamespace

from domain_llm.api_client import build_api_predictor
from domain_llm.config import ApiModelConfig


class FakeGroqClient:
    def __init__(self, text="Answer: yes\nRationale: ok"):
        self._text = text
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
    def _create(self, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self._text), finish_reason="stop"
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )
def test_groq_predictor_parses_and_counts_tokens():
    cfg = ApiModelConfig(provider="groq", model="llama-3.3-70b-versatile")
    p = build_api_predictor(cfg, client=FakeGroqClient())
    gens = p.generate([[{"role": "user", "content": "q"}]])
    assert gens[0].text.startswith("Answer: yes")
    assert gens[0].error is None
    assert gens[0].input_tokens == 10
    assert gens[0].output_tokens == 5
def test_factory_dispatches_by_provider():
    cfg = ApiModelConfig(provider="groq")
    assert type(build_api_predictor(cfg, client=FakeGroqClient())).__name__ == "GroqPredictor"