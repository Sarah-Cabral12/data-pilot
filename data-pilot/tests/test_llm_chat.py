import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

from src.llm_chat import ask_data_pilot


class AskDataPilotTests(unittest.TestCase):
    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("src.llm_chat.requests.post")
    def test_enables_reasoning_and_returns_reasoning_details(self, post):
        reasoning_details = [{"type": "reasoning", "data": "opaque"}]
        post.return_value = Mock(
            json=Mock(
                return_value={
                    "choices": [
                        {
                            "message": {
                                "content": "Resposta",
                                "reasoning_details": reasoning_details,
                            }
                        }
                    ]
                }
            )
        )

        result = ask_data_pilot([], pd.DataFrame())

        self.assertEqual(result["content"], "Resposta")
        self.assertEqual(result["reasoning_details"], reasoning_details)
        self.assertEqual(post.call_args.kwargs["json"]["reasoning"], {"enabled": True})

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("src.llm_chat.execute_tool", return_value="{}")
    @patch("src.llm_chat.requests.post")
    def test_preserves_reasoning_details_in_tool_follow_up(self, post, _execute_tool):
        reasoning_details = [{"type": "reasoning", "data": "opaque"}]
        assistant_tool_call = {
            "role": "assistant",
            "content": None,
            "reasoning_details": reasoning_details,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "get_top_cities", "arguments": "{}"},
                }
            ],
        }
        post.side_effect = [
            Mock(
                json=Mock(
                    return_value={"choices": [{"message": assistant_tool_call}]}
                )
            ),
            Mock(
                json=Mock(
                    return_value={
                        "choices": [
                            {
                                "message": {
                                    "content": "Resposta final",
                                    "reasoning_details": reasoning_details,
                                }
                            }
                        ]
                    }
                )
            ),
        ]

        result = ask_data_pilot([], pd.DataFrame())

        follow_up = post.call_args_list[1].kwargs["json"]
        self.assertEqual(follow_up["reasoning"], {"enabled": True})
        self.assertEqual(follow_up["messages"][-2], assistant_tool_call)
        self.assertEqual(result["content"], "Resposta final")
        self.assertEqual(result["reasoning_details"], reasoning_details)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch(
        "src.llm_chat.execute_tool",
        return_value='{"receita_total": 5120.0, "total_pedidos": 6, "ticket_medio": 853.33}',
    )
    @patch("src.llm_chat.requests.post")
    def test_formats_tool_results_when_model_returns_no_text(self, post, _execute_tool):
        post.side_effect = [
            Mock(
                json=Mock(
                    return_value={
                        "choices": [
                            {
                                "message": {
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call-1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_sales_summary",
                                                "arguments": "{}",
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                )
            ),
            Mock(
                json=Mock(
                    return_value={"choices": [{"message": {"content": None}}]}
                )
            ),
        ]

        result = ask_data_pilot([], pd.DataFrame())

        self.assertIn("Resumo das vendas", result["content"])
        self.assertIn("**Receita total:** R$ 5.120,00", result["content"])
        self.assertNotIn('\\"receita_total\\"', result["content"])

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    @patch("src.llm_chat.requests.post", side_effect=requests.Timeout)
    def test_reports_openrouter_timeout(self, _post):
        result = ask_data_pilot([], pd.DataFrame())

        self.assertIn("OpenRouter", result["content"])
        self.assertIn("tente novamente", result["content"])


if __name__ == "__main__":
    unittest.main()
