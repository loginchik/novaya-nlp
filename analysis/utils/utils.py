from contextlib import contextmanager
from typing import Generator

from joblib.parallel import BatchCompletionCallBack
from tqdm import tqdm


@contextmanager
def tqdm_joblib(tqdm_object: tqdm) -> Generator[tqdm, None, None]:
    """
    Контекстный менеджер, чтоб показывать прогресс-бар при запуске joblib.Parallel

    :param tqdm_object:
    :return:
    """

    class TqdmBatchCompletionCallback(BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = BatchCompletionCallBack
    import joblib.parallel

    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback

    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_callback
        tqdm_object.close()
