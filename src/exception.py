"""Custom exception that records the file and line where the error happened."""
import sys


def _error_message(error: BaseException, error_detail) -> str:
    _, _, tb = error_detail.exc_info()
    if tb is None:
        return str(error)
    file_name = tb.tb_frame.f_code.co_filename
    return f"Error in [{file_name}] line [{tb.tb_lineno}]: {error}"


class CustomException(Exception):
    def __init__(self, error: BaseException, error_detail=sys):
        super().__init__(str(error))
        self.error_message = _error_message(error, error_detail)

    def __str__(self) -> str:
        return self.error_message
