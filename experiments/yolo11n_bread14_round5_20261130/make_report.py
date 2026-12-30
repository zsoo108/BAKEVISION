"""Summarize executed CPU round-5 runs as a Korean Markdown report."""
import csv
from pathlib import Path
from statistics import median

from prepare import OUT, read

MODELS={
    'yolo11n8':'운영 YOLO11n 8종',
    'yolo26n8':'YOLO26n 8종',
    'yolo26n_dense8':'밀집 트레이 YOLO26n 8종',
    'single_s416_f10_e5':'YOLO11n 14종 · 단일 객체',
    'mosaic_s416_f10_e5':'YOLO11n 14종 · Mosaic',
    'paste_s416_f10_e5':'YOLO11n 14종 · Copy-Paste',
    'multi_s416_f10_e5':'YOLO11n 14종 · 실사 다중 객체',
    'multi_s416_f0_e5':'YOLO11n 14종 · 실사 다중 객체 · 동결 해제',
    'dino_clip_operations':'운영 정밀 사진 인식 · DINO+CLIP',
    'dino_clip_round3_archive':'3차 DINO+CLIP 저장 결과',
}

def csv_rows(file):
    with (OUT/file).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def f(row,k,places=1):
    return f"{float(row[k]):,.{places}f}" if row[k] else '—'

def ratio(row,num,denom):
    return f"{row[num]}/{row[denom]}"

def pct(row,k):
    return f"{100*float(row[k]):.1f}%" if row[k] else '—'

def table(rows, *, show_ap=False):
    if show_ap:
        output=['| 모델 | 입력 | 정답 있는 품목 | Precision | Recall | mAP50 | mAP50–95 |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    else:
        output=['| 모델 | 입력 | 위치·품목 | 실제 품목 수량 | 반복 수량 | 전체 트레이 | 오탐 / 미탐 | 병합 / 중복 | 금액 MAE | CPU 중앙값 | 최대 RSS |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        name=MODELS[row['model']]
        size=row['size'] if row['size']!='0' else '기본값'
        if show_ap:
            values=[name,size,row['classes_with_labels'],*(pct(row,k) for k in ('precision','recall','mAP50','mAP50_95'))]
        else:
            values=[name,size,ratio(row,'correct','targets'),ratio(row,'positive_exact','positive_counts'),
                   ratio(row,'repeated_exact','repeated_counts'),ratio(row,'exact','full_trays'),
                   f"{row['false_positive']} / {row['missed']}",f"{row['merges']} / {row['duplicates']}",
                   f"{f(row,'checkout_mae',0)}원",f"{f(row,'cpu_p50_ms')}ms",f"{f(row,'peak_rss_mib',0)} MiB" if row['peak_rss_mib'] else '—']
        output.append('| '+' | '.join(values)+' |')
    return '\n'.join(output)

def main():
    data=csv_rows('comparison.csv')
    metrics=lambda subset,scope:[row for row in data if row['subset']==subset and row['scope']==scope]
    phase=read(OUT/'validation_resolution.json')
    winner=phase['selected']['model']
    size=phase['selected']['size']
    real=metrics('real_tray_test','operating14')
    chosen=next(r for r in real if (r['model'],r['size'])==(winner,size))
    bench=read(OUT/'predictions'/f'{winner}_{size}.json')
    baseline=next(r for r in real if (r['model'],r['size'])==('yolo11n8','640'))
    real8=metrics('real_tray_test','common8')
    winner8=next(r for r in real8 if (r['model'],r['size'])==(winner,size))
    base8=next(r for r in real8 if (r['model'],r['size'])==('yolo11n8','640'))
    ordered=['# BAKEVISION CPU YOLO 14종 5차 실험','',
        f'실사 검증에서 선정한 모델은 **{MODELS[winner]}, 입력 {size}px**입니다. '
        f'실사 테스트의 운영 14종 위치·품목 동시 일치는 {ratio(chosen,"correct","targets")}개였고, '
        f'공통 품목에서는 {ratio(winner8,"correct","targets")}개였습니다. 해당 범위의 운영 YOLO11n 8종은 '
        f'{ratio(base8,"correct","targets")}개를 맞췄습니다. 운영 적용은 보류합니다. 여러 빵을 덮는 박스가 반복됐고, 처리 속도만으로는 실제 장바구니에 반영할 정확도를 확보할 수 없었습니다.','',
        '## 학습 및 데이터','',
        '- Intel Core i5-10210U에서 PyTorch CPU, Ultralytics 8.4.211, 스레드 3개, 416px, 배치 4, 워커 0, 5에폭으로 실험했습니다.',
        '- 단일 실사 111장, 실사 다중 객체 13장, 별도 Copy-Paste 합성 13장을 사용했습니다. 각 방식은 같은 단일 실사 기반에서 출발하며 실사 다중 객체와 합성은 각각 별도 비교군에만 추가했습니다.',
        '- 원본 촬영 그룹과 해시로 분리했습니다. dHash 대조에서 검증과 테스트 사이의 유사 프레임 1쌍을 찾아 테스트 프레임을 제외했습니다. 실사 6장의 평가 박스를 보완했습니다.',
        '- 운영 상품 ID와 학습 클래스 ID를 대조했고, 신규 클래스는 8·11·12·13·17·19입니다. 기존 운영 모델의 8종 분류 헤드는 같은 이름으로 전이했습니다.',
        '- 실사 검증 트레이 4장으로 방식과 해상도를 선택했습니다. 실사 테스트 트레이 8장에 주석된 운영 품목은 8종으로, 14종 전체의 실사 트레이 성능은 표본이 부족합니다. 8장 중 4장은 모든 품목에 주석이 있어 해당 4장의 금액과 전체 수량을 평가했습니다.','',
        '| 학습 방식 | 에폭당 중앙값 | 전체 최대 RSS | 검증 마지막 mAP50 | 검증 마지막 mAP50–95 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for run in sorted((OUT/'runs').iterdir()):
        events=[r for r in read(run/'process.json')['epochs_this_run'] if 1<=r['epoch']<=5]
        memory=read(run/'process.json')['peak_rss_mib']
        with (run/'results.csv').open(encoding='utf8',newline='') as fobj:
            epoch=list(csv.DictReader(fobj))[-1]
        ordered.append(f"| {MODELS[run.name]} | {median(r['seconds'] for r in events):.1f}초 | {memory:.0f} MiB | "
                       f"{100*float(epoch['metrics/mAP50(B)']):.1f}% | {100*float(epoch['metrics/mAP50-95(B)']):.1f}% |")
    chosen_curated=[r for r in real if r['model']!='dino_clip_round3_archive' and (r['size'] in ('416','0') or r['model'] in (winner,'yolo11n8'))]
    for subtitle,rows in [('실사 트레이 · 운영 14종 범위',chosen_curated),
                          ('실사 트레이 · 공통 8종 범위',[r for r in real8 if (r['model'],r['size']) in
                                                        [(q['model'],q['size']) for q in chosen_curated]])]:
        ordered.extend(['',f'## {subtitle}','',table(rows)])
    ordered.extend(['','## 독립 단일 객체 평가 · 운영 14종','',table(metrics('single_test','operating14'),show_ap=True),
                    '','단일 객체의 일부 외부 사진은 단일 박스 주변만 자른 이미지입니다. 비교 가중치는 과거에 별도 데이터 분할로 학습됐으므로 동일한 독립성을 보장할 수 없습니다. 실제 POS 투입 판단에는 실사 트레이를 우선했습니다.',
                    '','## 웹캠 재생 및 해석','',
                    f'선정 모델은 750ms 간격의 입력 20회 중 {bench["replay"]["accepted"]}회를 처리했습니다. '
                    f'프레임 디코드·추론·그리기·인코딩 중앙값은 {bench["replay"]["seconds"]*1000:.1f}ms, '
                    f'재생 처리율은 {bench["replay"]["fps"]:.2f} FPS입니다. '
                    '물리 웹캠과 브라우저·HTTP 지연은 재생 측정에 포함하지 않았습니다. '
                    '반복·혼합·접촉·가림·각도·빈 트레이의 통제 검사에는 별도 합성 12장을 사용했습니다.',
                    '',
                    '모델별·품목별 지표는 comparison.csv와 per_class.csv, 트레이별 품목·수량은 scene_details.csv와 quantities.csv, '
                    '혼동 건수는 confusion_matrix.csv에 기록했습니다. 실험 재현과 체크포인트 경로는 REPRODUCE.md에 있습니다.'])
    path=OUT/'BAKEVISION_CPU_YOLO14_5차_실험_보고서.md'
    path.write_text('\n'.join(ordered)+'\n',encoding='utf8')
    print(path)
if __name__=='__main__':
    main()



