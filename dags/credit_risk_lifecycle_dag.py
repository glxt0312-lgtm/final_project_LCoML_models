from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

PROJECT_DIR = "/opt/project"
ML_PYTHON = "${ML_PYTHON:-python}"

default_args = {
    "owner": "credit-risk-mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(seconds=10),
}

with DAG(
    dag_id="credit_risk_ml_lifecycle",
    description="End-to-end credit risk ML lifecycle: prepare -> evaluate -> validate -> publish",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["mlops", "credit-risk", "quality-gate"],
    params={
        "variant": Param(
            default="candidate",
            type="string",
            enum=["baseline", "candidate"],
            description="Model variant to train and evaluate",
        ),
        "release_version": Param(
            default="v1.0.0",
            type="string",
            description="Semantic release version for published artifacts",
        ),
    },
) as dag:
    prepare = BashOperator(
        task_id="prepare",
        bash_command=f"cd {PROJECT_DIR} && {ML_PYTHON} -m pipeline.prepare",
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{ML_PYTHON} -m pipeline.evaluate --variant '{{{{ params.variant }}}}'"
        ),
    )

    # retries=0: если Quality Gate вернул FAIL, повторный запуск того же отчёта не нужен
    validate = BashOperator(
        task_id="validate",
        retries=0,
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{ML_PYTHON} -m pipeline.validate --variant '{{{{ params.variant }}}}'"
        ),
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"{ML_PYTHON} -m pipeline.publish "
            f"--variant '{{{{ params.variant }}}}' "
            f"--release-version '{{{{ params.release_version }}}}'"
        ),
    )

    prepare >> evaluate >> validate >> publish