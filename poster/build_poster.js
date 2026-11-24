// F-OAL poster (Nhóm 12): A2 portrait, one slide, native charts.
// Numbers come from results/poster/* in the F-OAL-poster clone (mean of 3 seeds).
const pptxgen = require('pptxgenjs');

const pres = new pptxgen();
pres.defineLayout({ name: 'A2P', width: 16.54, height: 23.39 });
pres.layout = 'A2P';
pres.title = 'F-OAL: critical analysis and empirical demonstration (Nhóm 12)';
pres.theme = { headFontFace: 'Cambria', bodyFontFace: 'Calibri' };

const INK = '1F2A37', MUTED = '5B6472', LINE = 'D5DAE1';
const TINT_NEUTRAL = 'F3F5F8', TINT_GOOD = 'EEF6F3', TINT_WEAK = 'FFF3EC';
const ACCENT = '0F5C6E';
const COL = { foal: 'EB6834', ranpac: '2A78D6', slda: '1BAF7A', ncm: '9AA0A6', air: '6A3FB5' };
const HEAD = 'Cambria', BODY = 'Calibri';
const M = 0.6, W = 16.54, CW = W - 2 * M;

const s = pres.addSlide();
s.background = { color: 'FFFFFF' };

function card(x, y, w, h, fill, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill },
    rectRadius: 0.12, objectName: name });
}
function badge(x, y, label, fill) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.62, h: 0.62, fill: { color: fill }, line: { color: fill } });
  s.addText(label, { x, y, w: 0.62, h: 0.62, align: 'center', valign: 'middle', fontFace: HEAD, fontSize: 22,
    bold: true, color: 'FFFFFF', margin: 0, isTextBox: true });
}
function header(x, y, w, text, label, fill, size = 28) {
  badge(x, y, label, fill);
  s.addText(text, { x: x + 0.8, y: y - 0.04, w: w - 0.8, h: 0.7, fontFace: HEAD, fontSize: size, bold: true,
    color: INK, valign: 'middle', margin: 0, isTextBox: true });
}
function para(label, text, last = false) {
  return [
    { text: label + ' ', options: { bold: true, color: INK } },
    { text, options: { color: INK, breakLine: !last } },
  ];
}
const chartBase = (title) => ({
  showTitle: true, title, titleFontFace: BODY, titleFontSize: 17, titleColor: INK,
  catAxisLabelFontFace: BODY, catAxisLabelFontSize: 14, catAxisLabelColor: MUTED,
  valAxisLabelFontFace: BODY, valAxisLabelFontSize: 13, valAxisLabelColor: MUTED,
  valGridLine: { color: 'E3E6EA', size: 1 }, catGridLine: { style: 'none' },
  showLegend: true, legendPos: 'b', legendFontFace: BODY, legendFontSize: 13, legendColor: INK,
});

// ---------- Title block ----------
s.addText('F-OAL không quên và rất nhẹ, nhưng điểm số đến từ backbone và gãy khi dữ liệu lệch lớp', {
  x: M, y: 0.5, w: CW, h: 1.6, fontFace: HEAD, fontSize: 44, bold: true, color: INK, valign: 'top', margin: 0,
  isTextBox: true, objectName: 'Title' });
s.addText('Phản biện + thực nghiệm kiểm chứng F-OAL (Zhuang et al., NeurIPS 2024 [1]) · Nhóm 12 · Nhập môn Học máy, ĐH KHTN – ĐHQG-HCM', {
  x: M, y: 2.15, w: CW, h: 0.45, fontFace: BODY, fontSize: 19, color: MUTED, margin: 0, isTextBox: true });
s.addText('Nhóm: 24122014 · 24122029 · 24122050    Code: github.com/caoban123/F-OAL    W&B: project hcmus-foal-reproduction, tag "poster"', {
  x: M, y: 2.6, w: CW, h: 0.4, fontFace: BODY, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });

// ---------- Row 1: method + strengths ----------
const r1 = 3.35, r1h = 4.4;
card(M, r1, 6.9, r1h, TINT_NEUTRAL, 'Method card');
header(M + 0.35, r1 + 0.3, 6.2, 'F-OAL làm gì', '?', ACCENT, 26);
const boxes = ['ViT-B/16\nđóng băng', 'FF\ntrung bình CLS\n12 block', 'SP\nsigmoid(hP)\nD = 1000', 'RLS\nmỗi batch\n10 ảnh'];
boxes.forEach((t, i) => {
  const bx = M + 0.35 + i * 1.6;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y: r1 + 1.15, w: 1.4, h: 1.3, fill: { color: 'FFFFFF' },
    line: { color: LINE, width: 1 }, rectRadius: 0.08 });
  s.addText(t, { x: bx, y: r1 + 1.15, w: 1.4, h: 1.3, align: 'center', valign: 'middle', fontFace: BODY,
    fontSize: 15, color: INK, margin: 0.04, isTextBox: true });
  if (i < 3) {
    s.addShape(pres.shapes.LINE, { x: bx + 1.42, y: r1 + 1.8, w: 0.16, h: 0, line: { color: MUTED, width: 2,
      endArrowType: 'triangle' } });
  }
});
s.addText('Sau mỗi batch, W luôn bằng lời giải ridge trên mọi ảnh đã thấy:', {
  x: M + 0.35, y: r1 + 2.7, w: 6.2, h: 0.4, fontFace: BODY, fontSize: 17, color: INK, margin: 0, isTextBox: true });
s.addText('W = (ΦᵀΦ + γI)⁻¹ ΦᵀY,   γ = 1', {
  x: M + 0.35, y: r1 + 3.15, w: 6.2, h: 0.55, fontFace: HEAD, fontSize: 24, italic: true, color: INK, margin: 0,
  isTextBox: true });
s.addText('Chỉ học lớp cuối · không backward · không lưu ảnh cũ', {
  x: M + 0.35, y: r1 + 3.75, w: 6.2, h: 0.4, fontFace: BODY, fontSize: 16, color: MUTED, margin: 0, isTextBox: true });

const sx = M + 7.2, sw = CW - 7.2;
card(sx, r1, sw, r1h, TINT_GOOD, 'Strengths card');
header(sx + 0.35, r1 + 0.3, sw - 0.7, 'Ba điểm mạnh, đã kiểm lại', 'S', ACCENT, 26);
const strengths = [
  ['7,4·10⁻¹⁰', 'Học từng batch cho đúng kết quả học một lần trên toàn bộ dữ liệu: W lệch tương đối 7,4·10⁻¹⁰, dự đoán test trùng 100% (CIFAR-100, E1).'],
  ['8 MB · 27 s', 'Chỉ giữ ma trận R 1000×1000 và W, không lưu ảnh, không backward. Phần phân loại chạy hết luồng CIFAR-100 (5.000 batch) trong 27 s trên CPU (E3).'],
  ['68,8%', 'Ảnh đổi miền (mờ, nhiễu, xám, giảm phân giải), nhãn giữ nguyên: không quên lại có lợi. F-OAL giữ 68,8% trên mọi miền, thêm hệ số quên còn 65,5% (DTD, E12).'],
];
strengths.forEach(([num, txt], i) => {
  const y = r1 + 1.0 + i * 1.12;
  s.addText(num, { x: sx + 0.35, y, w: 2.45, h: 1.0, fontFace: HEAD, fontSize: 32, bold: true, color: ACCENT,
    valign: 'middle', margin: 0, isTextBox: true });
  s.addText(txt, { x: sx + 2.95, y, w: sw - 3.3, h: 1.0, fontFace: BODY, fontSize: 16, color: INK, valign: 'middle',
    margin: 0, isTextBox: true });
});

// ---------- Row 2: weakness 1 ----------
const r2 = 8.05, r2h = 6.0;
card(M, r2, CW, r2h, TINT_WEAK, 'Weakness 1 card');
header(M + 0.35, r2 + 0.3, CW - 0.7, 'Điểm yếu 1 · Điểm số đến từ backbone, không đến từ bộ phân loại', '1', COL.foal);
s.addText([
  ...para('Paper ngầm cho rằng:', 'cách học analytic (RLS) là lý do F-OAL vượt các phương pháp khác.'),
  ...para('Lý thuyết:', 'vì RLS = ridge trên toàn bộ dữ liệu (S1), F-OAL không vượt được một bộ phân loại tuyến tính học offline trên cùng feature. Trần do backbone quyết định.'),
  ...para('Cách thử (E3, E4):', 'giữ feature, đổi bộ phân loại (RanPAC [2], SLDA [3], NCM [4]); giữ F-OAL, đổi backbone (augreg_in1k, augreg2 của paper, DINOv2 [6]).'),
  ...para('Kết quả:', 'RanPAC ≥ F-OAL trên cả 3 dataset (Aircraft +2,0, hơn ở cả 3 seed). Từ cấu hình paper, nâng backbone lên DINOv2 thêm 1,4–15,6 điểm; thay bộ phân loại tốt nhất chỉ thêm ≤ 2. Backbone yếu hơn (in1k) mất 6,7–14,2.', true),
], { x: M + 0.35, y: r2 + 1.05, w: 5.3, h: 3.8, fontFace: BODY, fontSize: 16, valign: 'top', margin: 0,
  paraSpaceAfter: 8, isTextBox: true });
s.addChart(pres.charts.BAR, [
  { name: 'F-OAL', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [90.59, 85.86, 64.22] },
  { name: 'RanPAC', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [91.75, 86.11, 66.18] },
  { name: 'SLDA', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [89.97, 75.45, 61.00] },
  { name: 'NCM', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [83.43, 78.05, 37.36] },
], { x: M + 5.85, y: r2 + 0.95, w: 4.55, h: 3.9, barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 60,
  chartColors: [COL.foal, COL.ranpac, COL.slda, COL.ncm], valAxisMinVal: 0, valAxisMaxVal: 100,
  showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0', dataLabelFontFace: BODY,
  dataLabelFontSize: 11, dataLabelColor: INK,
  ...chartBase('Cùng feature, đổi bộ phân loại (A_avg %)'), objectName: 'Chart heads' });
s.addChart(pres.charts.BAR, [
  { name: 'Nâng backbone (augreg2 → DINOv2)', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [2.66, 1.40, 15.56] },
  { name: 'Thay bộ phân loại (F-OAL → RanPAC)', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [1.15, 0.25, 1.96] },
], { x: M + 10.55, y: r2 + 0.95, w: 4.45, h: 3.9, barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 60,
  chartColors: ['33415C', 'B4BAC2'], valAxisMinVal: 0, valAxisMaxVal: 18, showValue: true,
  dataLabelPosition: 'outEnd', dataLabelFormatCode: '0.0', dataLabelFontFace: BODY, dataLabelFontSize: 13,
  dataLabelColor: INK, ...chartBase('Từ cấu hình paper: A_avg tăng bao nhiêu'), objectName: 'Chart backbone vs head' });
card(M + 0.35, r2 + 5.0, CW - 0.7, 0.8, 'FFFFFF', 'Direction 1');
s.addText([
  { text: 'Hướng phát triển 1 · Đầu tư vào feature thay vì bộ phân loại: ', options: { bold: true, color: INK } },
  { text: 'backbone DINOv2 đưa Aircraft từ 64,2 lên 79,8 (+15,6), CIFAR +2,7; head kiểu RanPAC (chiếu ReLU M = 10.000, λ chọn trên train) thêm +1,2 CIFAR, +2,0 Aircraft.', options: { color: INK } },
], { x: M + 0.6, y: r2 + 5.0, w: CW - 1.2, h: 0.8, fontFace: BODY, fontSize: 17, valign: 'middle', margin: 0,
  isTextBox: true });

// ---------- Row 3: weakness 2 ----------
const r3 = 14.3, r3h = 5.5;
card(M, r3, CW, r3h, TINT_WEAK, 'Weakness 2 card');
header(M + 0.35, r3 + 0.3, CW - 0.7, 'Điểm yếu 2 · Dữ liệu lệch lớp: lớp ít ảnh bị lớp nhiều ảnh lấn át', '2', COL.foal);
s.addText([
  ...para('Paper ngầm cho rằng:', 'mỗi lớp có số ảnh như nhau (mọi benchmark trong paper đều cân bằng).'),
  ...para('Lý thuyết:', 'ridge tối thiểu tổng sai số bình phương trên mọi ảnh, nên lớp có N_c ảnh góp vào W tỉ lệ với N_c; lớp hiếm bị kéo về phía lớp đông.'),
  ...para('Cách thử (E11):', 'giữ luồng CIFAR-100 gốc, bớt ảnh mỗi lớp theo hàm mũ đến khi lớp đông nhất gấp ρ lần lớp ít nhất; test vẫn cân bằng.'),
  ...para('Kết quả (ρ = 100):', 'A_avg 90,6 → 72,4; 1/3 lớp hiếm 86,7% → 26,1%. NCM chỉ mất 12 điểm ở lớp hiếm; RanPAC (cũng là ridge) tụt giống F-OAL.', true),
], { x: M + 0.35, y: r3 + 1.05, w: 5.3, h: 3.35, fontFace: BODY, fontSize: 16, valign: 'top', margin: 0,
  paraSpaceAfter: 8, isTextBox: true });
const rhos = ['ρ=1', 'ρ=10', 'ρ=50', 'ρ=100'];
const lineOpts = (title, min) => ({ lineSize: 3, lineDataSymbol: 'circle', lineDataSymbolSize: 9,
  chartColors: [COL.foal, COL.air, COL.slda, COL.ncm], valAxisMinVal: min, valAxisMaxVal: 100,
  ...chartBase(title) });  // rho axis is categorical (not to scale)
s.addChart(pres.charts.LINE, [
  { name: 'F-OAL', labels: rhos, values: [86.67, 63.49, 37.36, 26.07] },
  { name: 'F-OAL + trọng số lớp', labels: rhos, values: [86.67, 85.30, 80.89, 76.22] },
  { name: 'SLDA', labels: rhos, values: [85.27, 81.42, 73.81, 65.57] },
  { name: 'NCM', labels: rhos, values: [77.48, 76.14, 71.15, 65.22] },
], { x: M + 5.85, y: r3 + 0.95, w: 4.55, h: 3.45, ...lineOpts('1/3 lớp hiếm: độ chính xác cuối (%)', 0),
  objectName: 'Chart rare classes' });
s.addChart(pres.charts.LINE, [
  { name: 'F-OAL', labels: rhos, values: [90.59, 85.88, 76.87, 72.38] },
  { name: 'F-OAL + trọng số lớp', labels: rhos, values: [90.59, 89.95, 88.45, 86.92] },
  { name: 'SLDA', labels: rhos, values: [89.97, 88.48, 85.08, 81.75] },
  { name: 'NCM', labels: rhos, values: [83.43, 83.07, 81.85, 80.76] },
], { x: M + 10.55, y: r3 + 0.95, w: 4.45, h: 3.45, ...lineOpts('A_avg (%) khi lệch lớp tăng', 60),
  objectName: 'Chart A_avg imbalance' });
card(M + 0.35, r3 + 4.55, CW - 0.7, 0.8, 'FFFFFF', 'Direction 2');
s.addText([
  { text: 'Hướng phát triển 2 · Đánh trọng số theo lớp, π_c = N / (K·N_c) như AIR [5], vẫn dạng đóng, không lưu ảnh: ', options: { bold: true, color: INK } },
  { text: 'ở ρ = 100, A_avg 72,4 → 86,9, lớp hiếm 26,1 → 76,2. Aircraft chỉ lên 26,1 → 34,6 (lớp hiếm 0,2 → 10,5) vì 33/100 lớp còn đúng 1 ảnh.', options: { color: INK } },
], { x: M + 0.6, y: r3 + 4.55, w: CW - 1.2, h: 0.8, fontFace: BODY, fontSize: 17, valign: 'middle', margin: 0,
  isTextBox: true });

// ---------- Row 4: other limits ----------
const r4 = 20.05, r4h = 1.9;
card(M, r4, CW, r4h, TINT_NEUTRAL, 'Other limits card');
s.addText('Giới hạn khác đã kiểm (chi tiết trong README)', { x: M + 0.35, y: r4 + 0.15, w: CW - 0.7, h: 0.5,
  fontFace: HEAD, fontSize: 22, bold: true, color: INK, margin: 0, isTextBox: true });
const others = [
  ['γ, D chọn trên test.', 'Chọn trên test cao hơn chọn trên validation 4,5 điểm (Aircraft), 2,4 (DTD), lớn hơn độ lệch giữa các seed. GCV chọn γ không nhìn test, ngang mặc định.'],
  ['float32.', 'Cấu hình paper (γ = 1, float64) không sao. Hạ xuống float32 với γ nhỏ thì R mất xác định dương: CIFAR γ = 0,001 còn 8,1% (float64: 90,5%). Đối xứng hoá R sau mỗi bước là đủ cứu.'],
  ['Nhãn đổi giữa luồng.', 'F-OAL không bỏ được nhãn cũ: 56,3%; RLS có hệ số quên λ = 0,99 đạt 70,0% (DTD, 20/40 lớp đổi nhãn).'],
];
const ow = (CW - 0.7 - 0.6) / 3;
others.forEach(([b, t], i) => {
  s.addText([{ text: b + ' ', options: { bold: true } }, { text: t }], { x: M + 0.35 + i * (ow + 0.3), y: r4 + 0.68,
    w: ow, h: 1.0, fontFace: BODY, fontSize: 15, color: INK, valign: 'top', margin: 0, isTextBox: true });
});

// ---------- Footer ----------
s.addText([
  { text: 'Cách đo: A_avg = độ chính xác trung bình sau mỗi task; mọi số là trung bình 3 seed (42, 123, 2026), ViT-B/16 augreg2_in21k_ft_in1k như paper; feature cache khớp số tái lập cũ 9/9 run (lệch ≤ 0,01 điểm). W&B (tag poster, nhóm poster_E1, E3, E4, E5, E10, E11, E12): forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction', options: { breakLine: true } },
  { text: '[1] Zhuang et al., F-OAL, NeurIPS 2024 · [2] McDonnell et al., RanPAC, NeurIPS 2023 · [3] Hayes & Kanan, Deep SLDA, CVPRW 2020 · [4] Zhou et al., SimpleCIL, IJCV 2024 · [5] Fang et al., AIR, arXiv 2408.10349 · [6] Oquab et al., DINOv2, TMLR 2024' },
], { x: M, y: 22.1, w: CW, h: 0.85, fontFace: BODY, fontSize: 12, color: MUTED, valign: 'top', margin: 0,
  paraSpaceAfter: 4, isTextBox: true });

pres.writeFile({ fileName: process.argv[2] || 'poster_foal_nhom12.pptx' }).then((f) => console.log('wrote', f));
