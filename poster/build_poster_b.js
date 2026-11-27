// F-OAL poster (Nhóm 12), layout B: claim -> data -> reasoning, two weakness columns.
// A2 portrait, one slide, native charts. Numbers from results/poster/* (mean of 3 seeds).
const pptxgen = require('pptxgenjs');
const QRCode = require('qrcode');

const INK = '1F2A37', MUTED = '5B6472', LINE = 'D5DAE1';
const TINT_NEUTRAL = 'F3F5F8', TINT_GOOD = 'EEF6F3', TINT_WEAK = 'FFF3EC';
const ACCENT = '0F5C6E', WEAK = 'C4511F';
const COL = { foal: 'EB6834', ranpac: '2A78D6', slda: '1BAF7A', ncm: '9AA0A6', air: '6A3FB5' };
const HEAD = 'Cambria', BODY = 'Calibri';
const W = 16.54, H = 23.39, M = 0.6, CW = W - 2 * M, GAP = 0.4, COLW = (CW - GAP) / 2;
const REPO = 'https://github.com/caoban123/F-OAL';

async function main() {
  const pres = new pptxgen();
  pres.defineLayout({ name: 'A2P', width: W, height: H });
  pres.layout = 'A2P';
  pres.title = 'F-OAL: critical analysis and empirical demonstration (Nhóm 12)';
  pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };
  const s = pres.addSlide();
  s.background = { color: 'FFFFFF' };

  const text = (t, o) => s.addText(t, { margin: 0, isTextBox: true, fontFace: BODY, color: INK, valign: 'top', ...o });
  const card = (x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
    { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.12, objectName: name });
  const badge = (x, y, label, fill) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.6, h: 0.6, fill: { color: fill }, line: { color: fill } });
    text(label, { x, y, w: 0.6, h: 0.6, align: 'center', valign: 'middle', fontFace: HEAD, fontSize: 22, bold: true,
      color: 'FFFFFF' });
  };
  const chartText = (title) => ({
    showTitle: true, title, titleFontFace: BODY, titleFontSize: 19, titleColor: INK,
    catAxisLabelFontFace: BODY, catAxisLabelFontSize: 16, catAxisLabelColor: MUTED,
    valAxisLabelFontFace: BODY, valAxisLabelFontSize: 14, valAxisLabelColor: MUTED,
    valGridLine: { color: 'E3E6EA', size: 1 }, catGridLine: { style: 'none' },
    showLegend: true, legendPos: 'b', legendFontFace: BODY, legendFontSize: 15, legendColor: INK,
  });

  const smallText = (title) => ({ ...chartText(title), titleFontSize: 15, catAxisLabelFontSize: 13,
    valAxisLabelFontSize: 12, legendFontSize: 12 });

  // ---------- Title band ----------
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 2.95, fill: { color: INK }, line: { color: INK },
    objectName: 'Title band' });
  text('F-OAL không quên và rất nhẹ, nhưng điểm số đến từ backbone và gãy khi dữ liệu lệch lớp', {
    x: M, y: 0.3, w: CW - 2.4, h: 1.5, fontFace: HEAD, fontSize: 42, bold: true, color: 'FFFFFF', objectName: 'Title' });
  text('Phản biện + thực nghiệm kiểm chứng F-OAL (Zhuang et al., NeurIPS 2024 [1]) · Nhập môn Học máy, ĐH KHTN – ĐHQG-HCM', {
    x: M, y: 1.9, w: CW - 2.4, h: 0.4, fontSize: 18, color: 'C9D1DB' });
  text('Nhóm 12 · 24122014 · 24122029 · 24122050', { x: M, y: 2.35, w: CW - 2.4, h: 0.4, fontSize: 17, color: 'C9D1DB' });
  const qr = await QRCode.toDataURL(REPO, { margin: 1, width: 600, color: { dark: '1F2A37', light: 'FFFFFF' } });
  s.addImage({ data: qr, x: W - M - 1.8, y: 0.3, w: 1.8, h: 1.8, altText: 'QR code to the team repository' });
  text('Code + W&B', { x: W - M - 1.8, y: 2.15, w: 1.8, h: 0.35, align: 'center', fontSize: 15, color: 'C9D1DB' });

  // ---------- Row A: method + strengths ----------
  const ra = 3.2, rah = 3.6;
  card(M, ra, COLW, rah, TINT_NEUTRAL, 'Method card');
  text('F-OAL làm gì', { x: M + 0.35, y: ra + 0.25, w: COLW - 0.7, h: 0.55, fontFace: HEAD, fontSize: 26, bold: true });
  const boxes = ['ViT-B/16\nđóng băng', 'FF: trung bình\nCLS 12 block', 'SP: sigmoid(hP)\nD = 1000', 'RLS: mỗi batch\n10 ảnh'];
  const bw = 1.5, bgap = (COLW - 0.7 - 4 * bw) / 3;
  boxes.forEach((t, i) => {
    const bx = M + 0.35 + i * (bw + bgap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y: ra + 0.95, w: bw, h: 1.05, fill: { color: 'FFFFFF' },
      line: { color: LINE, width: 1 }, rectRadius: 0.08 });
    text(t, { x: bx, y: ra + 0.95, w: bw, h: 1.05, align: 'center', valign: 'middle', fontSize: 14, margin: 0.04 });
    if (i < 3) s.addShape(pres.shapes.LINE, { x: bx + bw + 0.03, y: ra + 1.475, w: bgap - 0.06, h: 0,
      line: { color: MUTED, width: 2, endArrowType: 'triangle' } });
  });
  text([
    { text: 'Sau mỗi batch, W luôn bằng lời giải ridge trên mọi ảnh đã thấy:', options: { fontSize: 16, breakLine: true } },
    { text: 'W = (ΦᵀΦ + γI)⁻¹ΦᵀY,   γ = 1', options: { fontFace: HEAD, fontSize: 21, italic: true, breakLine: true } },
    { text: 'Chỉ học lớp cuối · không backward · không lưu ảnh cũ', options: { fontSize: 15, color: MUTED } },
  ], { x: M + 0.35, y: ra + 2.25, w: COLW - 0.7, h: 1.1, valign: 'top', paraSpaceAfter: 2 });

  const sx = M + COLW + GAP;
  card(sx, ra, COLW, rah, TINT_GOOD, 'Strengths card');
  text('Ba điểm mạnh, đã kiểm lại', { x: sx + 0.35, y: ra + 0.25, w: COLW - 0.7, h: 0.55, fontFace: HEAD, fontSize: 26,
    bold: true });
  const strengths = [
    ['7,4·10⁻¹⁰', 'Học từng batch cho đúng kết quả học một lần trên toàn bộ dữ liệu: W lệch tương đối 7,4·10⁻¹⁰, dự đoán test trùng 100% (CIFAR-100, P1)'],
    ['8 MB · 28 s', 'Chỉ giữ R 1000×1000 và W, không lưu ảnh, không backward. Phần phân loại chạy hết luồng CIFAR-100 (5.000 batch) trong 28 s trên CPU (P2)'],
    ['68,8%', 'Ảnh đổi miền (mờ, nhiễu, xám, giảm phân giải), nhãn giữ nguyên: F-OAL giữ 68,8% trên mọi miền, thêm hệ số quên còn 65,5% (DTD, P5)'],
  ];
  const tw = (COLW - 0.7 - 0.4) / 3;
  strengths.forEach(([num, cap], i) => {
    const tx = sx + 0.35 + i * (tw + 0.2);
    text(num, { x: tx, y: ra + 0.85, w: tw, h: 0.6, fontFace: HEAD, fontSize: 27, bold: true, color: ACCENT,
      valign: 'middle' });
    text(cap, { x: tx, y: ra + 1.5, w: tw, h: 2.0, fontSize: 14 });
  });

  // ---------- Row B: two weakness columns ----------
  const rb = ra + rah + 0.3, rbh = 12.9;
  const weakness = (x, n, cfg) => {
    const ix = x + 0.35, iw = COLW - 0.7;
    card(x, rb, COLW, rbh, TINT_WEAK, `Weakness ${n} card`);
    badge(ix, rb + 0.3, String(n), COL.foal);
    text(`Điểm yếu ${n}`, { x: ix + 0.78, y: rb + 0.3, w: iw - 0.78, h: 0.6, valign: 'middle', fontSize: 20, bold: true,
      color: WEAK });
    text(cfg.claim, { x: ix, y: rb + 1.0, w: iw, h: 1.1, fontFace: HEAD, fontSize: 28, bold: true });
    text([{ text: 'Paper ngầm cho rằng: ', options: { bold: true } }, { text: cfg.assume }],
      { x: ix, y: rb + 2.15, w: iw, h: 0.7, fontSize: 16 });
    const box = (bx, by, bw, bh) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y: by, w: bw, h: bh,
      fill: { color: 'FFFFFF' }, line: { color: 'FFFFFF' }, rectRadius: 0.08 });
    box(ix, rb + 2.95, iw, 4.45);
    cfg.chart(ix + 0.1, rb + 3.0, iw - 0.2, 4.35);
    const c2w = 3.75;
    box(ix, rb + 7.55, c2w, 3.5);
    cfg.chart2(ix + 0.05, rb + 7.6, c2w - 0.1, 3.4);
    text([{ text: 'Vì sao: ', options: { bold: true } }, { text: cfg.why }],
      { x: ix + c2w + 0.2, y: rb + 7.55, w: iw - c2w - 0.2, h: 3.5, fontSize: 15.5 });
    text([{ text: 'Cách thử: ', options: { bold: true } }, { text: cfg.how }],
      { x: ix, y: rb + 11.15, w: iw, h: 0.55, fontSize: 13.5, color: MUTED });
    card(ix, rb + 11.75, iw, 1.0, 'FFFFFF', `Direction ${n}`);
    text([{ text: `→ Hướng phát triển ${n}: `, options: { bold: true, color: WEAK } }, { text: cfg.fix }],
      { x: ix + 0.2, y: rb + 11.75, w: iw - 0.4, h: 1.0, fontSize: 15, valign: 'middle' });
  };

  weakness(M, 1, {
    claim: 'Điểm số đến từ backbone, không đến từ bộ phân loại',
    assume: 'cách học analytic (RLS) là lý do F-OAL vượt các phương pháp khác.',
    chart: (x, y, w, h) => s.addChart(pres.charts.BAR, [
      { name: 'Nâng backbone (augreg2 → DINOv2)', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [2.66, 1.40, 15.56] },
      { name: 'Thay bộ phân loại (F-OAL → RanPAC)', labels: ['CIFAR-100', 'DTD', 'Aircraft'], values: [1.15, 0.25, 1.96] },
    ], { x, y, w, h, barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 55, chartColors: ['33415C', 'B4BAC2'],
      valAxisMinVal: 0, valAxisMaxVal: 18, showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '+0.0',
      dataLabelFontFace: BODY, dataLabelFontSize: 16, dataLabelColor: INK,
      ...chartText('Từ cấu hình paper, A_avg tăng bao nhiêu điểm: backbone tới +15,6, bộ phân loại chỉ ≤ +2,0'),
      objectName: 'Chart backbone vs head' }),
    chart2: (x, y, w, h) => s.addChart(pres.charts.BAR, [
      { name: 'F-OAL', labels: ['CIFAR', 'DTD', 'Aircraft'], values: [90.59, 85.86, 64.22] },
      { name: 'RanPAC', labels: ['CIFAR', 'DTD', 'Aircraft'], values: [91.75, 86.11, 66.18] },
      { name: 'SLDA', labels: ['CIFAR', 'DTD', 'Aircraft'], values: [89.97, 75.45, 61.00] },
      { name: 'NCM', labels: ['CIFAR', 'DTD', 'Aircraft'], values: [83.43, 78.05, 37.36] },
    ], { x, y, w, h, barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 45,
      chartColors: [COL.foal, COL.ranpac, COL.slda, COL.ncm], valAxisMinVal: 0, valAxisMaxVal: 100,
      showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0', dataLabelFontFace: BODY,
      dataLabelFontSize: 10, dataLabelColor: INK,
      ...smallText('Cùng feature, đổi bộ phân loại: RanPAC ≥ F-OAL (A_avg %)'), objectName: 'Chart heads' }),
    why: 'RLS = ridge trên toàn bộ dữ liệu (điểm mạnh S1), nên F-OAL không vượt được một bộ phân loại tuyến tính học offline trên cùng feature: trần do backbone quyết định. Thực tế RanPAC [2] cao hơn F-OAL ở cả 3 dataset và cả 3 seed (Aircraft +2,0). Ngược lại, backbone yếu hơn (augreg_in1k) làm F-OAL mất 6,7–14,2 điểm.',
    how: 'P2 giữ feature, đổi bộ phân loại (RanPAC [2], SLDA [3], NCM [4]); P3 giữ F-OAL, đổi backbone (augreg_in1k, augreg2, DINOv2 [6]). 3 dataset × 3 seed.',
    fix: 'đầu tư vào feature. DINOv2 [6] đưa Aircraft 64,2 → 79,8 (+15,6), CIFAR +2,7; head kiểu RanPAC (chiếu ReLU M = 10.000, λ chọn trên train) thêm +1,2 CIFAR, +2,0 Aircraft.',
  });

  const rhos = ['ρ=1', 'ρ=10', 'ρ=50', 'ρ=100'];
  weakness(M + COLW + GAP, 2, {
    claim: 'Dữ liệu lệch lớp: lớp ít ảnh bị lớp nhiều ảnh lấn át',
    assume: 'mỗi lớp có số ảnh như nhau (mọi benchmark trong paper đều cân bằng).',
    chart: (x, y, w, h) => s.addChart(pres.charts.LINE, [
      { name: 'F-OAL', labels: rhos, values: [86.67, 63.49, 37.36, 26.07] },
      { name: 'F-OAL + trọng số lớp', labels: rhos, values: [86.67, 85.30, 80.89, 76.22] },
      { name: 'SLDA', labels: rhos, values: [85.27, 81.42, 73.81, 65.57] },
      { name: 'NCM', labels: rhos, values: [77.48, 76.14, 71.15, 65.22] },
    ], { x, y, w, h, lineSize: 3, lineDataSymbol: 'circle', lineDataSymbolSize: 10,
      chartColors: [COL.foal, COL.air, COL.slda, COL.ncm], valAxisMinVal: 0, valAxisMaxVal: 100,
      ...chartText('1/3 lớp hiếm nhất (CIFAR-100, %): F-OAL rơi 86,7 → 26,1; thêm trọng số lớp còn giữ 76,2'),
      objectName: 'Chart rare classes' }),
    chart2: (x, y, w, h) => s.addChart(pres.charts.LINE, [
      { name: 'F-OAL', labels: rhos, values: [90.59, 85.88, 76.87, 72.38] },
      { name: '+ trọng số', labels: rhos, values: [90.59, 89.95, 88.45, 86.92] },
      { name: 'SLDA', labels: rhos, values: [89.97, 88.48, 85.08, 81.75] },
      { name: 'NCM', labels: rhos, values: [83.43, 83.07, 81.85, 80.76] },
    ], { x, y, w, h, lineSize: 2.5, lineDataSymbol: 'circle', lineDataSymbolSize: 8,
      chartColors: [COL.foal, COL.air, COL.slda, COL.ncm], valAxisMinVal: 60, valAxisMaxVal: 100,
      ...smallText('A_avg cả 100 lớp (%): 90,6 → 72,4; có trọng số 86,9'), objectName: 'Chart A_avg imbalance' }),
    why: 'Ridge tối thiểu tổng sai số bình phương trên mọi ảnh, nên lớp có N_c ảnh góp vào W tỉ lệ với N_c: lớp hiếm bị kéo về phía lớp đông. Ở ρ = 100, 1/3 lớp hiếm rơi 86,7% → 26,1%. NCM (mỗi lớp một tâm, không học chung) chỉ mất 12 điểm ở lớp hiếm; RanPAC (cũng là ridge) tụt giống F-OAL: A_avg 75,0 ở ρ = 100.',
    how: 'P4 giữ luồng CIFAR-100 gốc, bớt ảnh mỗi lớp theo hàm mũ đến khi lớp đông gấp ρ lần lớp hiếm; test vẫn cân bằng. Trục ρ không theo tỉ lệ.',
    fix: 'đánh trọng số π_c = N/(K·N_c) như AIR [5], vẫn dạng đóng, không lưu ảnh: ρ = 100 A_avg 72,4 → 86,9. Aircraft chỉ lên 26,1 → 34,6 vì 33/100 lớp còn đúng 1 ảnh.',
  });

  // ---------- Row C: other limits ----------
  const rc = rb + rbh + 0.25, rch = 1.9;
  card(M, rc, CW, rch, TINT_NEUTRAL, 'Other limits card');
  text('Giới hạn khác đã kiểm (chi tiết trong README)', { x: M + 0.35, y: rc + 0.18, w: CW - 0.7, h: 0.5,
    fontFace: HEAD, fontSize: 22, bold: true });
  const others = [
    ['γ, D chọn trên test (P6).', 'Chọn trên test cao hơn chọn trên validation 4,5 điểm (Aircraft), 2,4 (DTD), lớn hơn độ lệch giữa các seed. GCV chọn γ không nhìn test, ngang mặc định.'],
    ['float32 (P7).', 'Cấu hình paper (γ = 1, float64) không sao. Hạ xuống float32 với γ nhỏ thì R mất xác định dương: CIFAR γ = 0,001 còn 8,1% (float64: 90,5%). Đối xứng hoá R là đủ cứu.'],
    ['Nhãn đổi giữa luồng (P8).', 'F-OAL không bỏ được nhãn cũ: 56,3%; RLS có hệ số quên λ = 0,99 đạt 70,0% (DTD, 20/40 lớp đổi nhãn).'],
  ];
  const ow = (CW - 0.7 - 0.6) / 3;
  others.forEach(([b, t], i) => text([{ text: b + ' ', options: { bold: true } }, { text: t }],
    { x: M + 0.35 + i * (ow + 0.3), y: rc + 0.72, w: ow, h: 1.15, fontSize: 15 }));

  // ---------- Footer ----------
  text([
    { text: 'Cách đo: A_avg = độ chính xác trung bình sau mỗi task; mọi số là trung bình 3 seed (42, 123, 2026), ViT-B/16 augreg2_in21k_ft_in1k như paper; feature cache khớp số tái lập cũ 9/9 run (lệch ≤ 0,01 điểm). W&B project hcmus-foal-reproduction: mỗi thí nghiệm P0–P8 có run tóm tắt (tag poster, nhóm poster_P*), bảng nối từng số trên poster với run nằm trong README; P0 = kiểm feature cache.', options: { breakLine: true } },
    { text: '[1] Zhuang et al., F-OAL, NeurIPS 2024 · [2] McDonnell et al., RanPAC, NeurIPS 2023 · [3] Hayes & Kanan, Deep SLDA, CVPRW 2020 · [4] Zhou et al., SimpleCIL, IJCV 2024 · [5] Fang et al., AIR, arXiv 2408.10349 · [6] Oquab et al., DINOv2, TMLR 2024' },
  ], { x: M, y: rc + rch + 0.12, w: CW, h: 0.85, fontSize: 12, color: MUTED, paraSpaceAfter: 4 });

  const out = process.argv[2] || 'poster_foal_nhom12.pptx';
  await pres.writeFile({ fileName: out });
  console.log('wrote', out, 'bottom of footer at', (rc + rch + 0.97).toFixed(2), 'of', H);
}
main();
