"""Prefect orchestration: python -m src.flow"""
from prefect import flow, task
from . import generate_data, data, features, train


@task
def t_generate(): generate_data.main()
@task
def t_split(): data.split_all()
@task
def t_feature_store(): features.build_feature_store()
@task
def t_train(): return train.run_experiments()
@task
def t_register(df): return train.register_and_freeze(df)
@task
def t_evaluate(name): return train.final_test(name)


@flow(name="ev-hub-training-pipeline")
def pipeline():
    t_generate(); t_split(); t_feature_store()
    df = t_train()
    best = t_register(df)
    return t_evaluate(best)


if __name__ == "__main__":
    pipeline()
