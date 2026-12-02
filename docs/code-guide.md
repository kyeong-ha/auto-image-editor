# 코드 안내서

이 프로그램의 코드를 처음 읽는 사람을 위한 안내서입니다. "어떤 파일이 무슨 일을 하고, 서로 어떻게 이어지며, 어디부터 읽으면 되는지"를 설명합니다.
단계마다의 세부 규칙과 기준값의 이유는 [설계](design.md), 말의 뜻은 [용어집](glossary.md)에 있습니다.

> 고침: 2026-12-02 · 한눈에 보기(파일 구조 마인드맵), 줄 수 다시 잼, 처리 흐름도, 일괄 처리 흐름도, 개발 규칙(브랜치·한글 경로·개인정보)
>
> 문서 목록: [README](../README.md) · [요구사항](requirements.md) · [사양서](specification.md) · [설계](design.md) ·
> **코드 안내** · [정확도](accuracy-report.md) · [속도·메모리](speed-memory.md) · [용어집](glossary.md)

**차례**
0. [한눈에 보기](#0-한눈에-보기)
1. [추천 읽기 순서](#1-추천-읽기-순서)
2. [폴더와 파일 구조](#2-폴더와-파일-구조)
3. [파일 사이의 관계](#3-파일-사이의-관계)
4. [한 장이 처리되는 과정 따라가기](#4-한-장이-처리되는-과정-따라가기)
5. [여러 장 처리와 저장](#5-여러-장-처리와-저장--batch_runnerpy)
6. [화면](#6-화면--guipy)
7. [직접 실험하며 공부하기](#7-직접-실험하며-공부하기)
8. [고치거나 기능을 더할 때 어디를 보면 되나](#8-고치거나-기능을-더할-때-어디를-보면-되나)
9. [개발 규칙](#9-개발-규칙)

## 0. 한눈에 보기

코드는 다섯 층입니다: **화면 → 일괄 처리 → 한 장 처리 → 분석 모듈 → 공용 도구**. 그 옆에 합성 이미지·채점 도구(`tools/`)와 자동 테스트(`tests/`)가 있습니다.

```mermaid
mindmap
  root((ScanCropper 코드))
    ui[화면]
      uifiles["app.py · gui.py"]
    batch[일괄 처리]
      batchfile["batch_runner.py"]
    one[한 장 처리]
      onefile["pipeline.py"]
    analysis[분석 모듈]
      find["문서 찾기 · 1차 탐색 모델 · 2차 탐색 모델 · 모델 고르기"]
      edge["종이 끝 · edge_bands · rough_edges · whole_image"]
      rest["기울기 · 넘버링 · 내용 · 부착물 · 자를 영역"]
    common[공용 도구]
      commonfiles["geometry · image_io · settings · review_image"]
    tools["tools/"]
      toolsfiles["합성 이미지 만들기 · 채점 · 문서 그림"]
    tests["tests/"]
      testsfiles["23개 파일 · 시험 300개"]
```
위 층일수록 "몇 장을 어디에 저장할지"만 알고, 아래 층일수록 이미지 분석 한 가지 일만 합니다. 파일별 줄 수와 역할은 [2장](#2-폴더와-파일-구조)에 있습니다.

| 항목 | 내용 |
|---|---|
| 입력 → 출력 | 스캔 이미지 폴더(JPG 등, 300dpi) → 그 폴더 안 `결과_날짜_시간` (완료 / 검수필요 / 오류, `처리결과.csv`, `처리기록.txt`) |
| 크기 | `auto_image_editor/` 20개 파일 약 10,800줄 · `tools/` 11개 파일 약 6,300줄 · `tests/` 23개 파일 시험 300개 |
| 가운데 함수 | `pipeline.process_file`(파일 읽기·오류 처리) → `pipeline.process_loaded`(한 장 처리의 "목차") |
| 설계 원칙 1 | **좌표만 계산하고, 이미지는 마지막에 원본에서 한 번만 돌리고 자른다** |
| 설계 원칙 2 | **확신이 없으면 검수필요로 보낸다** |

![한 장이 처리되는 과정](images/steps_pipeline.jpg)

**자세히**
- 원칙 1: 중간에 여러 번 돌리면 화질이 떨어지고 모서리가 잘려 나갑니다. 그래서 앞 단계들은 "어디를 얼마나 돌려 자를지"라는 숫자만 만들고, 마지막 변환 단계에서 한 번 적용합니다.
- 원칙 2: 틀린 결과를 완료에 넣는 것이 가장 나쁜 실패입니다. 의심스러우면 사유를 적어 검수필요로 보냅니다.
- 단계별 흐름도와 함수는 [4장](#4-한-장이-처리되는-과정-따라가기)에 있습니다.

## 1. 추천 읽기 순서

전체 그림 → `pipeline.py` 목차 → 단계별 파일 → 어려운 경우 → 여러 장·화면 순서로 읽습니다.

| 순서 | 읽을 것 | 왜 |
|---|---|---|
| 1 | 이 문서의 0~3장 | 전체 그림과 파일 관계 |
| 2 | `auto_image_editor/pipeline.py`의 `process_file`과 `process_loaded` | `process_file`은 파일 읽기와 오류 처리, `process_loaded`는 한 장을 처리하는 "목차" 같은 함수. 단계마다 어떤 함수를 부르는지만 먼저 훑기 |
| 3 | 이 문서의 4장을 보며 단계별 파일 | 처리 순서대로 한 파일씩 (아래 순서) |
| 4 | `second_search_model.py`, `shadow_anchor.py`, `edge_bands.py`, `rough_edges.py`, `whole_image.py`, `attachments.py` | 어려운 경우를 보완하는 부분 (처음에는 건너뛰어도 됨) |
| 5 | `batch_runner.py`, `gui.py` | 여러 장 처리·저장, 화면 |
| 6 | `tools/`, `tests/` | 합성 이미지·채점, 자동 테스트 |
| — | `geometry.py`, `image_io.py`, `settings.py`, `review_image.py` | 공용 도구. 순서대로 읽지 말고 필요할 때 찾아보기 |

3번의 단계별 파일 순서: `first_search_model.py` → `search_model_choice.py` → `angle_selector.py` → `numbering_reader.py` → `content_detector.py` → `crop_planner.py`

> **코드 읽는 요령**
> - 모든 함수 첫 줄에 기능 설명이 있습니다.
> - `if`/`elif`/`else` 같은 분기마다 `# CASE:` 주석으로 "어떤 경우에 이 코드가 실행되는지"가 적혀 있습니다.
> - 막히면 `# CASE:` 주석만 따라 읽어도 흐름이 보입니다.

## 2. 폴더와 파일 구조

프로그램은 `app.py`와 `auto_image_editor/` 20개 파일입니다. 표는 0장 마인드맵의 층 순서입니다. 굵은 글씨는 처음에 꼭 읽을 파일입니다.

| 층 | 파일 | 줄 수 | 역할 |
|---|---|---|---|
| 화면 | `app.py` | 65 | 시작 파일. 인자 없이 실행하면 화면, 폴더를 주면 명령줄 처리 |
| 화면 | `auto_image_editor/gui.py` | 387 | 화면 (폴더 선택, 진행률, 결과표, 요약창) |
| 일괄 처리 | `auto_image_editor/batch_runner.py` | 365 | 폴더 전체 처리, 여러 장 동시 처리, 저장, 결과표(CSV), 같은 번호·빠진 번호 |
| 한 장 처리 | `auto_image_editor/pipeline.py` | 1,001 | **한 장 처리의 전체 흐름** + 결과 분류(`decide_status`) |
| 분석: 문서 찾기 | `auto_image_editor/first_search_model.py` | 1,532 | **1차 탐색 모델**: 덮개 색 → 종이 영역 → 네 변 → 그림자 → 겹친 문서 의심 |
| 분석: 문서 찾기 | `auto_image_editor/shadow_anchor.py` | 262 | 1차 탐색 모델의 일부: 흰 덮개 위 흰 종이를 한 변 그림자로 찾기 |
| 분석: 문서 찾기 | `auto_image_editor/second_search_model.py` | 2,123 | **2차 탐색 모델**: 곧은 변 네 개로 둘러싸인 사각형 맞추기 |
| 분석: 문서 찾기 | `auto_image_editor/search_model_choice.py` | 807 | **모델 고르기**(`choose_search_model`)와 2차 결과 뒤처리 (아래 자세히) |
| 분석: 종이 끝 | `auto_image_editor/edge_bands.py` | 198 | 종이 끝 안쪽의 진한 띠(복사본 띠)를 종이로 남기기 |
| 분석: 종이 끝 | `auto_image_editor/rough_edges.py` | 369 | 울퉁불퉁한 종이 끝을 따라 덮개 줄이기, 종이 끝보다 바깥에 놓인 변을 종이 끝에 맞추기 |
| 분석: 종이 끝 | `auto_image_editor/whole_image.py` | 988 | 종이 끝이 보이지 않아 **이미지 전체가 문서**인 경우의 처리 (아래 자세히) |
| 분석: 기울기 | `auto_image_editor/angle_selector.py` | 104 | 기울기 기준 우선순위 |
| 분석: 넘버링 | `auto_image_editor/numbering_reader.py` | 450 | 넘버링 찾기·읽기(OCR), 본문 숫자와 구별하는 규칙 |
| 분석: 내용 | `auto_image_editor/content_detector.py` | 806 | 내용(잉크·그림) 영역 찾기, 작고 외딴 점·종이 끝 변색 띠 지우기 |
| 분석: 내용 | `auto_image_editor/attachments.py` | 229 | 종이 끝을 넘어 튀어나온 부착물(포스트잇 등) 찾기 |
| 분석: 자르기 | `auto_image_editor/crop_planner.py` | 556 | 자를 영역 계산, 기울기 미세 재보정 |
| 공용 도구 | `auto_image_editor/geometry.py` | 172 | 회전·이동 같은 좌표 계산, 직선, RANSAC |
| 공용 도구 | `auto_image_editor/image_io.py` | 127 | 한글 경로 읽기, 원본과 같은 화질 설정으로 저장, 확인용 JPG 저장(`save_jpeg_preview`) |
| 공용 도구 | `auto_image_editor/review_image.py` | 104 | 확인용 이미지 (찾은 외곽·넘버링·자른 영역을 그린 그림) |
| 공용 도구 | `auto_image_editor/settings.py` | 188 | 기준값 모음, `settings.txt` 읽기 (옛 설정 이름도 읽음) |
| 설정 | `settings.txt` | | 사용자가 기준값을 바꾸는 파일 (exe 옆에 둠) |
| tools | `tools/make_synthetic.py` | 3,485 | 합성 스캔 이미지 + 정답 만들기 (`--real-like`: 외부 이미지를 본뜬 합성 장면 10가지) |
| tools | `tools/make_pretest_set.py`, `make_picture_set.py` | 660, 328 | 사전 테스트 89장 + 정답표 / 그림·사진 진단 세트 262장 |
| tools | `tools/evaluate.py` | 676 | 합성 이미지로 정확도 자동 채점 |
| tools | `tools/evaluate_search_models.py` | 234 | 1차·2차 탐색 모델의 외곽만 mm로 비교 |
| tools | `tools/compare_evaluations.py` | 142 | 같은 세트의 두 결과표를 파일마다 견줌 (나빠진 파일 찾기) |
| tools | `tools/run_real_folder.py`, `make_result_sheets.py` | 52, 150 | 외부 이미지 폴더를 돌려 결과를 만들고, 세 열(외곽선·자르기선·결과) 시트로 모음 (결과는 저장소에 넣지 않음) |
| tools | `tools/make_before_after.py`, `make_doc_figures.py`, `make_doc_charts.py` | 99, 198, 250 | 문서용 그림·그래프 (합성 이미지만) |
| tests | `tests/` (23개 파일, 시험 300개) | | 자동 테스트 (`python -m pytest -q tests`) |
| 빌드 | `ScanCropper.spec` | | exe 만들기 설정 (PyInstaller) |
| 빌드 | `.github/workflows/build-windows.yml` | | Windows exe 자동 빌드와 시험 (main에 올릴 때·직접 실행할 때, [9장](#9-개발-규칙)) |

**자세히**
- `search_model_choice.py`는 모델 고르기 외에 2차 결과를 문서 찾기 결과로 바꾸기, 겹친 문서 다시 판정, 인쇄된 테두리 선·색 인쇄 선 판정을 맡습니다.
- `whole_image.py`가 하는 일은 네 가지입니다: ① 이미지 전체가 문서인지 판정 ② 바깥 여백이 끝나는 곳에서 자르기 (옅은 종이 끝 포함)
  ③ 글줄로 기울기 재기 ④ 보통 문서의 외곽 검산 (찾은 외곽을 바깥 여백 끝과 견줌).
- 줄 수는 2026-11-30에 `wc -l`로 잰 값입니다. 파일을 고치면 달라질 수 있습니다.

## 3. 파일 사이의 관계

`pipeline.py`가 분석 모듈을 차례로 부르는 "지휘자"이고, 분석 모듈끼리는 문서 찾기 결과(`PaperDetection`) 하나로 주고받습니다.

화살표는 "왼쪽 파일이 오른쪽 파일의 기능을 불러 쓴다"는 뜻입니다.
공용 도구(`geometry.py`·`settings.py`, `crop_planner.py`의 좌표계 함수 `make_rotated_frame`)로 가는 화살표와 작은 보조 호출은 일부 생략했습니다.

```mermaid
flowchart LR
    app[app.py] --> gui[gui.py]
    app --> batch[batch_runner.py]
    gui --> batch
    batch --> pipeline[pipeline.py]
    batch --> io[image_io.py]
    pipeline --> io
    batch --> review[review_image.py]
    pipeline --> first[first_search_model.py<br/>1차 탐색 모델]
    pipeline --> choice[search_model_choice.py<br/>모델 고르기]
    choice --> second[second_search_model.py<br/>2차 탐색 모델]
    choice --> first
    pipeline --> bands[edge_bands.py]
    pipeline --> rough[rough_edges.py]
    pipeline --> angle[angle_selector.py]
    pipeline --> numbering[numbering_reader.py]
    pipeline --> content[content_detector.py]
    pipeline --> attach[attachments.py]
    pipeline --> whole[whole_image.py]
    whole --> first
    content --> attach
    pipeline --> crop[crop_planner.py]
    first --> anchor[shadow_anchor.py]
    second --> first
    bands --> first
    rough --> first
    content --> crop
    first --> geometry[geometry.py]
    crop --> geometry
    pipeline --> settings[settings.py]
```

- **위쪽(화면·일괄 처리)**은 "몇 장을, 어디에 저장할지"만 알고 이미지 분석 방법은 모릅니다.
- **`pipeline.py`**가 분석 단계들을 순서대로 이어 붙이는 "지휘자"입니다.
- **아래쪽(분석 모듈)**은 서로를 거의 모르고 각자 자기 일만 합니다.
  문서 찾기 결과는 모두 `PaperDetection` 하나로 주고받습니다. 1차 탐색 모델이 만들고,
  2차 탐색 모델의 결과(`SecondSearchFit`)는 `search_model_choice`가 `PaperDetection`으로 바꿉니다.
  종이 끝 다듬기(`edge_bands`·`rough_edges`)와 `whole_image`는 `PaperDetection`을 받아 고쳐 돌려줍니다.

### 단계 사이에 주고받는 데이터

| 데이터(클래스) | 만드는 곳 | 내용 |
|---|---|---|
| `LoadedImage` | `image_io.read_image` | 원본 픽셀, DPI, 원본 저장 설정 |
| `PaperDetection` | `first_search_model.run_first_search` (2차 결과로 바뀔 수 있음) | 종이 마스크, 네 변(`SideLine`), 종이 모양 꼭짓점, 덮개 색, 겹침 의심, 울퉁불퉁한 변 등 |
| `SecondSearchFit` | `second_search_model.run_second_search` | 2차 탐색 모델의 사각형, 확실한지, 변마다 지지율·그림자 폭 |
| `AngleDecision` | `angle_selector` (2차 탐색 모델·이미지 전체·넘버링 글자줄 기준은 `pipeline.process_loaded`) | 기울기, 기준(2차 탐색 모델/경계선/평행한 두 변/…), 믿을 만한지 |
| `NumberingResult` | `numbering_reader.find_numbering` | 읽은 번호, 확신도, 위치, 외따로 있는지, 모서리 구역 안인지 |
| 내용 점들 | `content_detector.detect_content_points` | 내용 전체를 감싸는 볼록 껍질 점들 |
| `CropPlan` | `crop_planner.plan_crop` | 바로 세운 좌표계에서의 자를 직사각형 |
| `ProcessResult` | `pipeline.process_loaded` | 결과 이미지, 분류(완료/검수필요), 사유, 참고, 넘버링, 보정 각도 |
| `FileOutcome` | `batch_runner.save_outcome` | 결과표 한 줄 (저장 위치 포함) |

## 4. 한 장이 처리되는 과정 따라가기

한 장은 0~10단계를 거치고, **3-1에서 보통 문서와 '이미지 전체' 문서로 갈립니다**. `pipeline.py`의 `process_loaded`를 옆에 띄워 놓고 읽으세요.

```mermaid
flowchart TD
    A["0. 불러오기<br/>process_file → read_image"] --> B["1. 1차 탐색 모델<br/>run_first_search"]
    B --> C["2·3. 2차 탐색 모델과 모델 고르기<br/>choose_search_model"]
    C --> D{"3-1. 이미지 전체가 문서인가<br/>document_fills_image"}
    D -- "예: 종이 끝이 보이지 않음" --> E["3-2. 바깥 여백 끝에서 자르기<br/>글줄로 기울기 재기"]
    D -- "아니오: 보통 문서" --> F["4. 종이 끝 다듬기<br/>edge_bands · rough_edges"]
    F --> G["5. 기울기<br/>angle_selector"]
    E --> H["6. 넘버링<br/>read_numbering"]
    G --> H
    H --> I["7. 내용<br/>attachments · content_detector"]
    I --> J["8. 자를 영역<br/>plan_crop"]
    J --> K["9. 원본에서 한 번 변환<br/>render_output"]
    K --> L["10. 분류<br/>decide_status"]
    L --> M(["완료 / 검수필요"])
    A -. "읽기 실패·처리 중 예외" .-> N(["오류"])
```
'이미지 전체' 문서는 4(종이 끝 다듬기)와 5(변으로 정하는 기울기)를 건너뛰고 3-2에서 잰 글줄 기울기를 씁니다.
10에서도 바깥 여백 깊이·인쇄 선·외곽 검산은 보통 문서만 합니다. 오류는 `process_file`이 읽기 실패와 처리 중 예외를 결과로 바꾼 것입니다.

| | 보통 문서 | '이미지 전체' 문서 |
|---|---|---|
| 어떤 문서 | 종이 끝이 보이는 문서 | 흰 바탕을 가득 채운 복사본처럼 종이 끝이 보이지 않는 문서 |
| 종이 끝 | 찾은 네 변 + 종이 끝 다듬기(4단계) | **바깥 여백**(이미지 끝에 닿은 글자 없는 띠)이 끝나는 곳인 **테두리** |
| 기울기 | 5단계의 우선순위 | 글줄 기울기 (자르기의 ±0.8° 재보정도 하지 않음) |
| 분류 전 확인 | 바깥 여백 깊이, 인쇄 선, 외곽 검산 | 하지 않음 |

**작업용 축소 이미지**: 300dpi 원본은 A4 한 장이 약 2500×3500픽셀로 큽니다. 그래서 문서 찾기는 **150dpi로 줄인 작업 이미지**에서 하고,
넘버링 읽기와 최종 자르기만 원본 해상도로 합니다. 두 좌표계 사이 변환은 `pipeline.py`의 `ScaleMapping`이 맡습니다.

각 단계의 기준값과 "왜"는 아래 표 오른쪽 열의 설계 절에 있습니다.

- 0단계(파일 읽기)는 `process_loaded`를 부르는 `process_file`에 있습니다. 읽기 실패와 처리 중 예외를 '오류' 결과로 바꾸는 곳도 여기입니다.
- 표의 단계 번호는 코드 주석 번호와 다릅니다: 표 1~4 = 코드 `# 1~3`, 표 5 = `# 4`, 표 6 = `# 5`, 표 7 = `# 6`, 표 8 = `# 7`, 표 9~10 = `# 8`과 그 뒤.
- 3-1에서 '이미지 전체' 문서로 판정되면 3-2로 가고 4는 건너뜁니다. 보통 문서는 3-2를 건너뛰고 4로 갑니다.

| 단계 | 함수 (파일) | 하는 일 (요약) | 설계 |
|---|---|---|---|
| 0. 불러오기 | `pipeline.process_file` → `image_io.read_image`, 그다음 `process_loaded`의 `make_work_image` | 한글 경로 읽기, DPI 정하기, 150dpi 작업 이미지 | [2](design.md#2-불러오기) |
| 1. 1차 탐색 모델 | `first_search_model.run_first_search` | 덮개 색을 알아내 종이 영역을 가려내고 네 변·그림자를 찾음 | [3](design.md#3-1차-탐색-모델-first_search_modelpy) |
| 2. 2차 탐색 모델 | `second_search_model.run_second_search` | 곧은 변 네 개로 둘러싸인 사각형을 직접 맞추고 '확실함' 판정 | [4-2](design.md#4-2-찾는-방법-second_search_modelrun_second_search-2026-11-01-1단계-2026-11-02-빠른-판처리-흐름에-넣음) |
| 3. 모델 고르기 | `search_model_choice.choose_search_model` | 2차가 확실하고 1차보다 맞을 때만 2차 결과로 바꿈 | [4-3](design.md#4-3-모델-고르기-search_model_choicechoose_search_model-설정-use_second_search_model-기본-켬) |
| 3-1. 이미지 전체 판정 | `whole_image.document_fills_image` | 종이·덮개 색이 같아 못 찾았고 찾은 종이 밖에 잉크가 넓으면 이미지 전체를 문서로 (그러면 3-2, 아니면 4) | [4-6](design.md#4-6-이미지-전체가-문서인-경우-whole_imagepy-2026-11-11) |
| 3-2. 바깥 여백 끝에서 자르기 | `whole_image.whole_image_detection`, `find_margin_frame`, `text_ink_mask`, `estimate_text_angle`, `apply_margin_frame` | (이미지 전체 문서만) 변마다 바깥 여백이 끝나는 곳·옅은 종이 끝을 찾아 그 바깥을 빼고, 글줄로 기울기를 잼 | [4-7](design.md#4-7-바깥-여백이-끝나는-곳에서-자르기-whole_imagefind_margin_frame-2026-11-12--13) |
| 4. 종이 끝 다듬기 | `edge_bands.extend_over_printed_bands`, `rough_edges.follow_rough_edges` | (보통 문서만) 복사본 띠는 종이로, 울퉁불퉁한 변은 실제 종이 끝을 따라 | [6](design.md#6-종이-끝-다듬기) |
| 5. 기울기 | `angle_selector.choose_angle_from_sides` | 기준 우선순위대로 기울기를 정함 (변으로 못 정하면 `pipeline.read_numbering`으로 넘버링 글자줄을 먼저 읽음) | [7](design.md#7-기울기-기준-angle_selectorpy) |
| 6. 넘버링 | `pipeline.read_numbering` → `numbering_reader.find_numbering` | 우측 하단만 원본 해상도로 OCR, 본문 숫자 구별 | [8](design.md#8-넘버링-numbering_readerpy) |
| 7. 내용 | `attachments.find_protruding_attachments`, `content_detector.detect_content_points` | 튀어나온 부착물을 먼저 찾아 그 위 글씨는 빼고, 잉크·그림 영역을 돌리기 전에 찾고 잡티를 지움 | [9](design.md#9-내용-찾기-content_detectorpy) |
| 8. 자를 영역 | `pipeline.fill_missing_corners`, `crop_planner.plan_crop`, `attachments.split_attachment_by_paper_edge` | 비용이 가장 작은 직사각형, ±0.8° 재보정, 부착물을 종이 끝 안팎으로 나눔 | [10](design.md#10-자를-영역-crop_plannerpy) |
| 9. 변환 | `pipeline.render_output` | 회전 + 자르기를 아핀 변환 하나로 합쳐 원본에 한 번 적용 | [11](design.md#11-최종-변환과-결과-분류-pipelinerender_output-decide_status) |
| 10. 분류 | `pipeline.margin_outside_paper_mm`, `whole_image.outline_margin_mismatch`, `decide_status` (아래 자세히) | 문서 바깥 여백 깊이 재기, 외곽 검산, 검수 사유 모으기 | [11](design.md#11-최종-변환과-결과-분류-pipelinerender_output-decide_status) |

**자세히** (단계별로 하는 일)
- **0. 불러오기**: 바이트로 읽어 한글 경로에 대응합니다. DPI는 파일에서 읽고, 없으면 300으로 봅니다.
  DPI 정보가 없거나 이상하고 긴 변이 1,500픽셀 미만인 작은 사본은 긴 변 297mm 가정으로 해상도를 어림합니다. 150dpi 작업 이미지를 만듭니다.
- **1. 1차 탐색 모델**: 스캐너 띠 덮기 → 조명 고치기 → 덮개 색(k-평균) → 덮개 색과 다른 곳 칠하기(마할라노비스 거리) → 네 변 RANSAC →
  종이 끝 정밀 재기·그림자 판정 → 찢어진 곳 → 겹친 문서 의심. 색 차이가 아주 작으면 한 변 그림자 기준(`shadow_anchor`)을 씁니다.
- **2. 2차 탐색 모델**: 덮개 색 가설마다, 기울기 후보마다 8mm 토막의 밝기·색 계단을 변 방향으로 더해 변 후보를 찾습니다.
  변 검사를 통과한 가장 큰 사각형을 고른 뒤 '확실함'을 판정합니다.
- **3. 모델 고르기**: 2차가 확실하고, 변 너머 글자·모서리 너머 종이가 없고, 1차와 변마다 견주어 2차가 맞을 때만 2차 결과로 바꿉니다.
- **5. 기울기**: 2차 탐색 모델 → 그림자 → 평행한 두 변(2° 이하) → 수직인 두 변 → 넘버링 글자줄 → 가장 긴 변 순서로 씁니다.
  - 변으로 정하지 못하면 `process_loaded`가 대략의 기울기로 넘버링을 먼저 읽어 그 글자줄을 씁니다 (6단계에서 정한 기울기로 한 번 더 읽습니다).
  - '이미지 전체' 문서는 이 순서를 타지 않고 3-2에서 잰 글줄 기울기를 씁니다.
- **6. 넘버링**: 바로 세운 우측 하단(40% × 25%)만 원본 해상도로 세 가지 이미지(원본·선 강조·대비 강화)로 OCR합니다. 본문 숫자와 구별하는 규칙을 적용합니다.
- **7. 내용**: 블랙햇(주변보다 어두운 가는 획) + 색 채널별 잉크 + 넓게 칠해진 그림을 찾습니다. 돌리기 전에 찾고, 작고 외딴 점은 지웁니다.
- **8. 자를 영역**: 접히거나 찢어진 모서리를 채웁니다. "덮개 − 0.1 × 종이" 비용이 가장 작은 직사각형을 적분 영상으로 찾고, ±0.8° 재보정합니다.
- **9. 변환**: 원본에 `cv2.warpAffine`을 한 번만 적용합니다.
- **10. 분류**: 찾은 문서 바깥 여백 깊이를 거리 변환으로 잽니다. 보통 문서는 바깥 여백이 끝나는 곳을 따로 재어 찾은 외곽과 견줍니다(외곽 검산).
  - 넘버링이 가려졌는지는 `pipeline.numbering_surroundings_off_paper`, `hidden_area_in_main_corner`가 잽니다.
  - 종이 끝이 인쇄된 테두리 선인지는 `search_model_choice.printed_line_boundary_sides`, `colored_line_boundary_sides`가 봅니다 (보통 문서만).
  - 이렇게 모은 값을 `decide_status`가 받아 검수 사유를 정합니다.

**핵심 아이디어를 쉬운 말로**

- **덮개 색 알아내기**: 이미지 테두리에는 대부분 덮개가 찍혀 있습니다. 테두리 색을 비슷한 것끼리 묶고, 가운데(종이일 가능성이 큼)와 가장 다른 큰 묶음을 덮개로 봅니다.
- **종이 끝은 안쪽에서 찾기**: 종이에서 바깥으로 나가며 종이 색이 끊기는 곳을 찾습니다.
  밖에서 들어오며 처음 종이 색을 만나는 곳을 쓰면, 그림자가 어두워지다 종이 색과 비슷해지는 지점을 종이 끝으로 착각합니다.
- **2차 탐색 모델의 '길게 더하기'**: 흰 덮개 위 흰 종이처럼 한 점에서는 안 보이는 경계도, 변 방향으로 수백 픽셀을 더하면 잡음보다 커져 보입니다.
- **확인한 여백만 자르기** ('이미지 전체' 문서):
  - 잘라 내는 것은 글자가 없음을 확인한 테두리 바깥 여백뿐입니다. 테두리 안쪽은 어떤 것도 자르지 않습니다.
  - 그래서 처음 보는 문서에서 틀려도 결과는 "여백이 남는다"이지 "글자가 잘린다"가 아닙니다.
  - 옅은 종이 끝도 위의 '길게 더하기'와 같은 생각으로 찾습니다. 변을 구간으로 나눠 구간마다 잉크를 뺀 색의 중앙값을 모으면, 한 점에서는 안 보이는 색 계단이 보입니다.
- **모델 고르기의 '모서리' 증거**: 덮개는 종이 뒤에서 모서리를 돌아 이어지고 종이는 모서리에서 끝납니다.
  두 외곽 사이 띠가 모서리에서 이웃 변 바깥 덮개와 이어지면 그 띠는 덮개입니다.
- **내용은 돌리기 전에 찾기**: 축소 이미지를 돌리면 종이 끝 줄이 물결처럼 얼룩져 가는 잉크처럼 보입니다.
  그래서 기울어진 원래 모습에서 잉크를 찾고, 찾은 표시만 바로 세운 좌표로 옮깁니다.
- **자를 영역의 비용**: 덮개 픽셀 하나를 남기는 것을 종이 픽셀 하나를 잃는 것보다 10배 나쁘게 봅니다.
  그래서 좁은 홈 하나를 없애려고 변 전체의 종이 띠를 자르지는 않습니다.

## 5. 여러 장 처리와 저장 — `batch_runner.py`

여러 작업 프로세스가 한 장씩 맡아 **처리와 저장까지 끝내고**, 결과 요약만 모아 결과표를 씁니다.

```mermaid
flowchart LR
    A["폴더의 이미지 목록<br/>list_images"] --> B["작업 프로세스 여러 개<br/>ProcessPoolExecutor"]
    B --> C["한 장 처리<br/>process_file"]
    C --> D["저장<br/>save_outcome"]
    D --> E["결과 요약만 돌려줌<br/>FileOutcome"]
    E --> F["같은 번호·빠진 번호<br/>label_duplicates · find_missing_numbers"]
    F --> G["처리결과.csv · 처리기록.txt"]
```
C·D는 작업 프로세스 안에서, 나머지는 처음 프로세스에서 합니다.

- **여러 장을 동시에 처리**하려고 작업 프로세스를 여러 개 띄웁니다 (`ProcessPoolExecutor`).
  동시 처리 수는 직접 준 값(`--workers`) → 설정 `worker_count`(기본 1) 순서로 정하고, 설정이 0이면 자동(CPU 코어 수 − 1, 최대 4)입니다.
  1이면 작업 프로세스 없이 처음 프로세스에서 한 장씩 처리합니다 (기본값, 메모리 4GB PC 대비).
  파이썬은 한 프로세스 안에서는 계산을 동시에 하기 어렵습니다(GIL). 그래서 프로세스를 나눠 CPU 코어를 모두 씁니다.
- 작업 프로세스마다 OCR 엔진을 **한 번만** 준비해 계속 씁니다 (`_init_worker`). 엔진 준비에 시간이 걸리기 때문입니다.
- 큰 이미지를 프로세스 사이에 주고받으면 느립니다. 그래서 **저장까지 작업 프로세스에서 끝내고** 결과 요약(`FileOutcome`)만 돌려줍니다.
- 저장 위치: 원본 폴더 안 `결과_날짜_시간/완료|검수필요|오류`. 같은 이름이 있으면 `이름 (2).jpg`.
- 검수필요·오류는 `파일명_확인용.jpg`도 저장합니다. 원본조차 읽지 못한 파일은 `파일명_오류내용.txt`.
- 모두 끝나면 같은 넘버링에 `(2)`, `(3)`을 붙이고, 연속 번호 중 빠진 번호를 찾고, `처리결과.csv`와 `처리기록.txt`를 씁니다.
- 취소하면 아직 시작하지 않은 파일은 건너뛰고, 처리 중인 파일은 끝까지 마칩니다.

## 6. 화면 — `gui.py`

처리는 별도 스레드에서 돌고, 한 장이 끝날 때마다 신호로 화면에 알려 창이 멈추지 않습니다.

- PySide6(Qt)로 만든 창입니다. 처리는 **별도 스레드**(`BatchWorker`, `QThread`)에서 돌립니다.
  한 장이 끝날 때마다 **신호(Signal)**로 화면에 알려 표와 진행률을 갱신합니다. 그래서 처리 중에도 창이 멈추지 않습니다.
- 시작을 누를 때마다 `settings.txt`를 다시 읽습니다.
- 끝나면 요약창(완료/검수필요/오류 수, 같은 번호, 빠진 번호, 바꾼 설정)과 "넘버링 미인식 파일" 안내창을 띄웁니다.

### 개인정보 보호를 위한 코드
| 하는 일 | 코드 위치 |
|---|---|
| OCR 모델을 인터넷에서 받지 않고 프로그램에 들어 있는 파일만 쓰도록 경로를 직접 지정 | `numbering_reader.model_directory`, `NumberingReader._get_engine` |
| OCR 계산기(ONNX Runtime)의 사용 통계 전송 끄기 (아래 자세히) | `app.py` 맨 위, `numbering_reader.py` 맨 위와 `disable_onnxruntime_telemetry` |
| 결과는 고른 폴더 안 `결과_날짜_시간`에만 저장, 원본은 읽기만 함 | `batch_runner.create_result_dir`, `save_outcome` |
| 위 사용 통계가 꺼져 있는지 자동 검사 | `tests/test_offline.py` |

자세히: 사용 통계 전송은 다른 모듈보다 **먼저** 환경 변수 `ORT_DISABLE_TELEMETRY=1`을 설정하고, 엔진을 만들기 전에 `disable_telemetry_events()`를 불러 끕니다.

## 7. 직접 실험하며 공부하기

합성 이미지를 만들고 → 처리하고 → 정답과 견주는 세 단계로 코드의 반응을 직접 봅니다.

```bash
# 1) 합성 이미지 10장 만들기 (정답 JSON도 함께 생김)
python -m tools.make_synthetic --out 실험 --count 10 --seed 5
python -m tools.make_synthetic --out 어려운실험 --count 10 --seed 5 --hard          # 어려운 상황 2~4개씩
python -m tools.make_synthetic --out 울퉁불퉁실험 --count 10 --seed 5 --rough-edges  # 울퉁불퉁한 변

# 2) 프로그램으로 처리해 보기 (화면 없이)
python app.py 실험

# 3) 정답과 비교해 정확도 보기 (실패한 경우 확인용 그림을 '실패' 폴더에 저장)
python -m tools.evaluate --data 실험 --report 보고서.md --failures 실패
python -m tools.evaluate --data 실험 --report 보고서_1차만.md --no-second-search-model   # 2차 탐색 모델을 끄고 비교

# 4) 자동 테스트
python -m pytest -q tests
```

- `settings.txt`의 값을 하나 바꾸고(예: `numbering_min_score = 0.95`) 다시 처리해 보세요. 그 값이 결과에 어떤 영향을 주는지 바로 보입니다.
- `tools/make_synthetic.py`의 `SampleOptions`로 특정 상황(예: 찢어짐 + 그림자)만 골라 만들 수 있습니다. 해당 코드가 어떻게 반응하는지 따라가기 쉽습니다.
- 확인용 이미지의 색: 초록 = 찾은 문서 외곽, 파랑 = 그림자, 빨강 = 넘버링, 노랑 = 실제로 자른 영역.

## 8. 고치거나 기능을 더할 때 어디를 보면 되나

기준값은 `settings.txt`, 검수 규칙은 `decide_status`, 단계별 동작은 4장 표의 파일을 봅니다.

| 하고 싶은 일 | 볼 곳 |
|---|---|
| 기준값 조정 | `settings.txt` (다시 빌드 불필요), 기본값 자체는 `settings.py` |
| 설정 이름 바꾸기 | `settings.py`의 필드와 `RENAMED_SETTINGS`(옛 이름도 읽게), `settings.txt`, 사양서 6장 (아래) |
| 검수필요로 보내는 규칙 추가·변경 | `pipeline.decide_status` (+ README·사양서 5장의 표) |
| 1차·2차 탐색 모델 중 무엇을 쓸지 | `search_model_choice.choose_search_model`, `second_search_is_better` |
| 넘버링 형식 변경 | `settings.NUMBERING_PATTERN` (`numbering_reader`가 가져다 씀) |
| 넘버링을 찾는 영역·도장 구역 크기 | `settings.txt`의 `numbering_search_*_ratio`, `numbering_zone_*_ratio` |
| 겹친 2장을 나누는 기능 추가 | `first_search_model.detect_overlap` 다음 단계 + `pipeline.process_loaded` |
| '이미지 전체' 문서의 자르기 기준 (바깥 여백·테두리·옅은 종이 끝) | `whole_image.py` 맨 위의 상수 `MARGIN_*`, `FRAME_*`, `FAINT_EDGE_*`와 `find_margin_frame` |
| 외곽 검산 기준 | `whole_image.outline_margin_mismatch`, 상수 `OUTLINE_CHECK_*` |
| 외부 이미지 폴더로 결과 시트 만들기 | `tools/run_real_folder.py` → `tools/make_result_sheets.py` (시트는 저장소에 넣지 않음) |
| 결과표에 열 추가 | `batch_runner.write_csv`, `FileOutcome` |
| 화면 바꾸기 | `gui.py` |
| 새 상황을 합성 이미지로 만들기 | `tools/make_synthetic.py`의 `SampleOptions`, `build_paper`, `generate_sample` |

- 설정 이름을 바꾸면 [사양서 6장](specification.md#6-사용자가-조정할-수-있는-기준값-settingstxt)의 표도 함께 고칩니다.
- 새 상황을 더할 때는 기본값에서 난수를 쓰지 않게 해, 기존 시드 이미지가 그대로 나오게 합니다.

## 9. 개발 규칙

작업 브랜치에서 고치고 → 시험을 모두 통과시키고 → PR로 main에 스쿼시 머지하면 Windows 빌드가 돕니다.

```mermaid
flowchart LR
    A["작업 브랜치<br/>wip/model-v3.1"] -- "PR" --> B["main<br/>스쿼시 머지"]
    B --> C["Windows 빌드 자동 실행"]
    C --> C1["테스트"] --> C2["exe 빌드"] --> C3["인터넷 차단 상태<br/>동작 확인"] --> C4["사전 테스트<br/>89장 채점"]
    B -. "머지 뒤 main을<br/>작업 브랜치에 합침" .-> A
```
빌드 결과물은 Actions 실행 화면에서 내려받습니다 (보관: main 빌드 7일, 다른 브랜치 빌드 1일).

| 분류 | 규칙 | 내용 |
|---|---|---|
| 코드 | 이름 | 변수·함수 이름은 직관적이고 누구나 알기 쉽게 (예: `run_first_search`, `second_search_is_better`) |
| 코드 | 함수 설명 | 모든 함수 첫 줄에 기능 설명 (docstring) |
| 코드 | 분기 주석 | 모든 `if`/`elif`/`else`에 `# CASE:` 주석으로 어떤 경우에 실행되는지 |
| 코드 | 한글 경로 | 테스트·도구에서 한글 경로에 이미지를 쓰거나 읽을 때 `cv2.imwrite`·`cv2.imread`를 쓰지 않는다. 쓰기는 `image_io.save_jpeg_preview`, 읽기는 `image_io.read_image` 또는 바이트 읽기(`np.fromfile` + `cv2.imdecode`). Windows의 OpenCV는 한글 경로를 다루지 못해 파일이 써지지 않는다 (2026-11-13 Windows 빌드 #109·#110 실패 원인) |
| 개인정보 | 이미지 | 실제 업무 파일은 저장소·클라우드·대화에 절대 올리지 않는다. 외부 이미지와 그 결과 그림도 저장소에 넣지 않는다. 개발·시험·문서 그림은 합성 이미지로만 |
| 개인정보 | 읽은 글자 | 실제 이미지(외부 이미지·실제 업무 파일)에서 읽은 글자·번호·문구는 문서·코드·테스트·커밋 메시지 어디에도 쓰지 않는다. "넘버링 읽음", "바닥글"처럼 겉모습과 측정값(mm·각도·장수)만 적는다 (2026-11-14 커밋 이력에서도 모두 지움) |
| 품질 | 나빠짐 금지 | 고치기 전에 통과하던 파일이 나빠지지 않아야 한다. 새 규칙이 걸리는 파일을 고치기 전·후 코드로 다시 채점해 확인 |
| 품질 | 정확도 우선 | 속도보다 정확도. 확신이 없으면 검수필요 |
| 품질 | 시험 | 고친 것마다 `tests/`에 시험을 더하고 `python -m pytest -q tests`가 모두 통과해야 올린다 |
| 브랜치 | 작업 브랜치 | 작업은 `wip/model-v3.1`에서 한다. 알고리즘이 크게 바뀌지 않는 오류 수정은 버전을 올리지 않고 작업 브랜치에서 계속한다 (2026-11-07 결정. 그때 작업 브랜치는 `wip/model-v2`) |
| 브랜치 | main | main에는 작업 브랜치에서 PR을 만들어 스쿼시 머지로 올린다. 머지는 사용자가 정한다. 머지 뒤 main을 작업 브랜치에 합쳐 둘을 맞춘다 |
| 빌드 | Windows 빌드 | main에 올리면 자동으로 돈다 (테스트 → exe 빌드 → 인터넷 차단 상태 동작 확인 → 사전 테스트 89장 채점). 다른 브랜치는 Actions 화면의 Run workflow로 직접 실행할 때만 돈다 (2026-11-07부터) |
| 기록 | 정확도 | 시험 결과는 [정확도 기록](history/accuracy-log.md)에 날짜별로, 요약은 [정확도 보고서](accuracy-report.md)에 남긴다 |
