# Image for the imitation-learning jobs: the AWS PyTorch training image + our scripts. The launcher stages a small build context (never the whole repo):
#   src/ptr/training/*.py  libs/diffusion_policy/diffusion_policy/model/diffusion/*.py  assets/resnet18-f37072fd.pth  plan.json  git_diff.txt
ARG AWS_REGION
FROM 763104351884.dkr.ecr.${AWS_REGION}.amazonaws.com/pytorch-training:2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker

# SageMaker's PyTorch container looks for user code here; SAGEMAKER_PROGRAM (set by the launcher) points at the entry script.
ENV SAGEMAKER_SUBMIT_DIRECTORY /opt/ml/code

RUN pip install --no-cache-dir scipy opencv-python-headless einops \
    && rm -rf /root/.cache/pip /tmp/* /var/tmp/*

COPY src/ /opt/ml/code/src/
COPY libs/ /opt/ml/code/libs/
COPY assets/ /opt/ml/code/assets/
COPY plan.json /opt/ml/code/plan.json
COPY git_diff.txt /opt/ml/code/git_diff.txt
ENV IL_RESNET18_WEIGHTS /opt/ml/code/assets/resnet18-f37072fd.pth
