import unittest
from unittest.mock import MagicMock, patch

from engine.wp_client import get_posts


class GetPostsRetryTests(unittest.TestCase):
    @patch("engine.wp_client.time.sleep")
    @patch("engine.wp_client.request")
    def test_retries_gateway_timeout_and_caps_page_size(self, mock_request, mock_sleep):
        timeout_response = MagicMock()
        timeout_response.status_code = 504
        timeout_response.headers = {}

        success_response = MagicMock()
        success_response.status_code = 200
        success_response.json.return_value = [{"id": 1}]

        mock_request.side_effect = [timeout_response, success_response]

        posts = get_posts("https://example.com", "user", "app-password", 10, per_page=100)

        self.assertEqual(posts, [{"id": 1}])
        self.assertEqual(mock_request.call_count, 2)
        self.assertEqual(mock_request.call_args.kwargs["params"]["per_page"], 50)
        mock_sleep.assert_called_once()

    @patch("engine.wp_client.time.sleep")
    @patch("engine.wp_client.request")
    def test_does_not_retry_authentication_errors(self, mock_request, mock_sleep):
        response = MagicMock()
        response.status_code = 401
        response.raise_for_status.side_effect = __import__("requests").HTTPError("401", response=response)
        mock_request.return_value = response

        with self.assertRaises(__import__("requests").HTTPError):
            get_posts("https://example.com", "user", "bad-password", 10)

        self.assertEqual(mock_request.call_count, 1)
        mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
