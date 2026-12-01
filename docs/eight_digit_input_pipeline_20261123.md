# 8분할 입력 읽기·포장 분리 후보

직렬 진단에서 8분할 입력 변환이 기준보다 4.350~4.387ms 느렸다. 행마다 global load 뒤 shuffle을 기다리는 순서 대신 loader32행/초기compute16행을 먼저 읽고 비트를 포장한다. d0의 빈word7은 최상위 부호가 있는 word54 읽기에 사용한다. 논리적 읽기는 계수당65→64이며 4배 트래픽 절약이 아니다.

실제 helper의 모든1747 basis bit·무작위/경계5847입력,374208word를 기존함수 및독립bit배선과대조해ASan/UBSan을통과했다. native+PTX최종링크:conv96reg·stack/local0,나머지4kernel기계어동일. GPU정답·속도는미검증이다.
