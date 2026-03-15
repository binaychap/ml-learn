import openai_llm_agent


def test_hello():
    assert openai_llm_agent.hello() == "Hello from openai-llm-agent!"
