# 스캔 문서 자동 자르기 (auto-image-editor)

스캐너로 스캔한 문서 이미지에서 문서를 찾아 **기울기를 바로잡고 문서 크기에 딱 맞게 잘라** 저장하는 Windows 프로그램입니다.
문서 우측 하단 등에 찍힌 **넘버링(도장 번호)을 읽어** 결과표에 정리합니다.

- 인터넷을 사용하지 않습니다. 이미지는 PC 밖으로 나가지 않습니다.
- 원본 파일은 바꾸거나 옮기지 않습니다.

## 사용 방법

### 1. 프로그램 받기
1. GitHub 저장소의 **Actions** 탭 → **Windows 실행 파일 빌드** → 가장 최근의 성공(초록 체크) 실행을 엽니다.
2. 아래쪽 **Artifacts**의 `ScanCropper-windows`를 내려받아 압축을 풉니다.
   (Artifacts는 저장 용량 때문에 main 빌드는 7일, 다른 브랜치 빌드는 1일만 보관됩니다. 지난 실행이면 Actions 탭에서 [Run workflow]로 다시 빌드하세요.
   저장 용량(무료 500MB)이 차면 빌드는 성공해도 Artifacts가 비어 있을 수 있습니다. 이때는 다음 날 다시 빌드하세요)
3. 풀린 `ScanCropper` 폴더를 원하는 곳에 둡니다. **폴더째** 있어야 실행됩니다.

### 2. 실행
1. `ScanCropper` 폴더 안의 `ScanCropper.exe`를 더블클릭합니다.
2. 처음 실행할 때 "Windows의 PC 보호" 창이 뜨면 **추가 정보 → 실행**을 누릅니다.
   (판매용 인증서로 서명하지 않은 프로그램이라 나오는 안내입니다.)
3. **폴더 선택**으로 스캔 이미지가 있는 폴더를 고르고 **시작**을 누릅니다.

### 3. 결과
고른 폴더 안에 `결과_날짜_시간` 폴더가 만들어집니다.

| 위치 | 내용 |
|---|---|
| `완료/` | 정상 처리된 파일 (원래 파일명, 원본과 같은 화질 설정) |
| `검수필요/` | 확인이 필요한 파일의 자동 처리 결과와 `파일명_확인용.jpg` |
| `오류/` | 처리하지 못한 파일의 `파일명_확인용.jpg` 또는 `파일명_오류내용.txt` |
| `처리결과.csv` | 파일별 결과, 넘버링, 보정 각도, 사유 (엑셀에서 열림) |
| `처리기록.txt` | 오류 상세 내용 (문제가 생겼을 때 개발자에게 전달) |

- 화면의 표에서 줄을 두 번 누르면 확인용 이미지나 결과 이미지가 열립니다.
- 넘버링을 읽지 못한 파일이 있으면 끝난 뒤 **넘버링 미인식 파일** 안내창이 뜹니다.
- 같은 넘버링이 여러 파일에서 나오면 두 번째부터 `0003 (2)`처럼 표시합니다. 중간에 빠진 번호도 요약창에 보여 줍니다.

확인용 이미지의 색: 초록 = 찾은 문서 외곽, 파랑 = 경계선(그림자), 빨강 = 넘버링, 노랑 = 실제로 자른 영역

### 검수필요로 분류되는 경우
- 2장이 겹쳐 스캔된 것으로 보일 때
- 넘버링을 읽지 못했거나, 읽었지만 확실하지 않을 때
  (넘버링은 우측 하단에서만 찾으므로 다른 위치에 찍힌 넘버링은 "넘버링 미인식"이 됨.
  확신도가 낮음, 주변에 다른 글자가 있음, 모서리 구역 밖에서 찾음,
  포스트잇·검정 영역에 일부가 가려졌을 수 있음, 우측 하단에 검정 영역·포스트잇 같은 덩어리가 있음
  — 틀린 번호를 완료로 처리하지 않기 위함)
- 문서의 곧은 변을 찾지 못해 기울기 기준이 부족할 때
- 종이와 여백 색이 거의 같아(미농지 등) 문서 외곽을 믿기 어려울 때
- 문서가 너무 작게 잡혔거나 대부분 이미지 끝에 닿아 있을 때
- 찾은 문서 바깥까지 잘라 결과에 여백이 1.5mm 이상 남았을 때 (문서 밖 얼룩·글자를 내용으로 봤거나 문서 외곽을 잘못 찾은 경우.
  찢어진 모서리·사다리꼴 날개·펼친 봉투 덮개처럼 문서 모양 때문에 남는 여백과 글자 아래 그림자는 세지 않고 완료로 처리)

### 기준값 바꾸기 (`settings.txt`)
`ScanCropper` 폴더의 `settings.txt`를 메모장으로 열어, 바꾸고 싶은 줄 맨 앞의 `#`을 지우고 숫자를 고친 뒤 저장합니다.
다음에 [시작]을 누르면 적용되고, 바꾼 내용은 결과 요약창과 `처리기록.txt`에 적힙니다. 각 값의 뜻은 파일 안에 설명되어 있습니다.
(예: 넘버링 확신도 기준, 넘버링 모서리 구역 크기, 동시에 처리할 파일 수)

### 사전 테스트용 합성 이미지
같은 Actions 실행 화면의 Artifacts에서 `pretest-images`를 내려받으면, 상황별 합성 이미지 89장(미농지 15장, 봉투 4장, 흰 종이 + 흰 덮개 4장, 접힌 모서리 9장, 찢어진 모서리 5장, 한글 문서 9장 포함)과
`정답표.csv`(넘버링 정답, 예상 결과, 확인할 점)가 들어 있습니다. 압축을 푼 폴더를 프로그램으로 처리해 정답표와 비교해 보세요.

## 개인정보 보호

- 프로그램은 인터넷 없이 동작합니다. 문자 인식(OCR) 모델도 프로그램 안에 들어 있습니다.
- 문자 인식 계산기(ONNX Runtime)에는 기본으로 사용 통계(기기·OS 정보, 프로그램 경로, 모델 이름, 처리 시간)를
  Microsoft로 보내는 기능이 켜져 있어, 프로그램이 시작할 때 이 기능을 끕니다 (2026-10-24 빌드부터).
  이미지 내용이나 이미지 파일 경로는 이 통계에 들어가지 않는 것을 확인했습니다. 이전 빌드를 이미 실행했다면 새 빌드로 바꿔 주세요.
- 확실히 하고 싶으면 Windows 방화벽에서 `ScanCropper.exe`의 외부 연결을 막아 두세요.
  (Windows 보안 → 방화벽 및 네트워크 보호 → 고급 설정 → 아웃바운드 규칙 → 새 규칙 → 프로그램 → `ScanCropper.exe` → 연결 차단)
  막아도 프로그램은 똑같이 동작합니다. 자동 빌드에서도 인터넷을 막은 상태로 동작을 확인합니다.
- 바탕화면·문서 폴더가 **OneDrive로 백업**되고 있으면 원본과 결과가 프로그램과 상관없이 클라우드에 올라갑니다.
  OneDrive 동기화 대상이 아닌 폴더(예: `C:\스캔작업`)에서 작업하세요.
- 실제 스캔 이미지는 이 저장소에 올리지 마세요. (`.gitignore`가 이미지 파일을 막아 둡니다.)

## 개발자용

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt     # Windows: .venv\Scripts\pip

python app.py                         # 화면 실행
python app.py 폴더경로                 # 화면 없이 명령줄로 처리
python -m pytest -q tests             # 자동 테스트 (합성 이미지를 실행 중에 만듦)

# 합성 이미지로 정확도 측정
python -m tools.make_synthetic --out 합성폴더 --count 100 --seed 2          # --mino: 미농지만
python -m tools.make_synthetic --out 어려운폴더 --count 400 --seed 71 --hard # 어려운 상황 2~4개씩 겹친 세트 (--mino와 함께 쓸 수 있음)
python -m tools.make_synthetic --out 봉투폴더 --count 60 --seed 502 --envelope # 서류봉투·돈봉투 (세 번에 한 번은 덮개가 펼쳐짐)
python -m tools.make_synthetic --out 흰종이폴더 --count 140 --seed 801 --white-shadow # 흰 덮개 위 흰 종이 + 한 변 그림자
python -m tools.make_synthetic --out 새상황폴더 --count 500 --seed 107 --varied       # 한글·표·그림·그래프·서식·접히거나 찢어진 모서리 섞음
python -m tools.make_synthetic --out 넓은폴더 --count 1200 --seed 901 --broad        # 옅은 색 종이·복사본 띠·좁은 여백·두 단·덮개 연 스캔·150dpi·사진 등
python -m tools.make_synthetic --out 그라데이션폴더 --count 300 --seed 911 --cover-gradient  # 덮개 색이 크게 바뀌는 그라데이션 (다른 옵션에 더할 수 있음)
python -m tools.make_synthetic --out 울퉁불퉁폴더 --count 300 --seed 914 --rough-edges    # 두 변 이상이 심하게(1.5~5mm) 울퉁불퉁 (다른 옵션에 더할 수 있음)
python -m tools.evaluate --data 합성폴더 --report 보고서.md --failures 실패폴더
python -m tools.make_pretest_set --out 사전테스트                           # 상황별 89장 + 정답표
python -m tools.make_picture_set --out 그림진단                           # 그림·사진 문서 진단 세트 262장 (묶음 폴더별로 채점)

pyinstaller ScanCropper.spec --noconfirm   # exe 빌드 (Windows에서 실행해야 Windows용이 나옴)
```

- 프로그램 사양서 (기술 스택, 시스템 요구사항, 기능·제약, 조정 가능한 기준값, 전후 비교): [docs/specification.md](docs/specification.md)
- 정확도 보고서 (합성 이미지 기준): [docs/accuracy-report.md](docs/accuracy-report.md)
- 처리 속도와 메모리 (400~1500장): [docs/speed-memory.md](docs/speed-memory.md)
- 코드 공부 안내서: [docs/code-guide.md](docs/code-guide.md)
- 처리 흐름과 설계: [docs/design.md](docs/design.md)
- 요구사항: [docs/requirements.md](docs/requirements.md)
- 기준값(1mm 여백, 평행 허용 2°, 확신도 0.8 등): 기본값은 `auto_image_editor/settings.py`, 바꿀 때는 `settings.txt`
