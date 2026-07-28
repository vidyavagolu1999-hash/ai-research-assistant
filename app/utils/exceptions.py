class AppException(Exception):
    """Base app exception -> mapped to a clean HTTP response by main.py handler."""
    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class DocumentNotFoundError(AppException):
    def __init__(self, document_id: str):
        super().__init__(f"Document '{document_id}' not found", status_code=404)


class DocumentNotProcessedError(AppException):
    def __init__(self, document_id: str):
        super().__init__(f"Document '{document_id}' has not finished processing yet", status_code=409)


class InvalidFileTypeError(AppException):
    def __init__(self, filename: str):
        super().__init__(f"'{filename}' is not a supported file type (PDF only)", status_code=415)
