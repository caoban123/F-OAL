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

  // ---------- Title band ----------
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 3.15, fill: { color: INK }, line: { color: INK },
    objectName: 'Title band' });
  text('F-OAL không quên và rất nhẹ, nhưng điểm số đến từ backbone và gãy khi dữ liệu lệch lớp', {
    x: M, y: 0.4, w: CW - 2.5, h: 1.6, fontFace: HEAD, fontSize: 42, bold: true, color: 'FFFFFF', objectName: 'Title' });
  text('Phản biện + thực nghiệm kiểm chứng F-OAL (Zhuang et al., NeurIPS 2024 [1]) · Nhập môn Học máy, ĐH KHTN – ĐHQG-HCM', {
    x: M, y: 2.1, w: CW - 2.5, h: 0.4, fontSize: 18, color: 'C9D1DB' });
  text('Nhóm 12 · 24122014 · 24122029 · 24122050', { x: M, y: 2.55, w: CW - 2.5, h: 0.4, fontSize: 17, color: 'C9D1DB' });
  const qr = await QRCode.toDataURL(REPO, { margin: 1, width: 600, color: { dark: '1F2A37', light: 'FFFFFF' } });
  s.addImage({ data: qr, x: W - M - 1.95, y: 0.35, w: 1.95, h: 1.95, altText: 'QR code to the team repository' });
  text('Code + W&B', { x: W - M - 1.95, y: 2.4, w: 1.95, h: 0.35, align: 'center', fontSize: 15, color: 'C9D1DB' });

  // ---------- Row A: method + strengths ----------
  const ra = 3.45, rah = 3.35;
  card(M, ra, COLW, rah, TINT_NEUTRAL, 'Method card');
  text('F-OAL làm gì', { x: M + 0.35, y: ra + 0.25, w: COLW - 0.7, h: 0.55, fontFace: HEAD, fontSize: 26, bold: true });
  const boxes = ['ViT-B/16\nđóng băng', 'Trung bình\nCLS 12 block', 'Chiếu ngẫu nhiên\nsigmoid, D = 1000', 'RLS mỗi\nbatch 10 ảnh'];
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
    { text: 'W = (ΦᵀΦ + γI)⁻¹ΦᵀY', options: { fontFace: HEAD, fontSize: 21, italic: true, breakLine: true } },
    { text: 'Chỉ học lớp cuối · không backward · không lưu ảnh cũ', options: { fontSize: 15, color: MUTED } },
  ], { x: M + 0.35, y: ra + 2.2, w: COLW - 0.7, h: 1.05, valign: 'top', paraSpaceAfter: 2 });

  const sx = M + COLW + GAP;
  card(sx, ra, COLW, rah, TINT_GOOD, 'Strengths card');
  text('Ba điểm mạnh, đã kiểm lại', { x: sx + 0.35, y: ra + 0.25, w: COLW - 0.7, h: 0.55, fontFace: HEAD, fontSize: 26,
    bold: true });
  const strengths = [
    ['7,4·10⁻¹⁰', 'Học từng batch = học một lần trên toàn bộ dữ liệu; dự đoán trùng 100% (E1)'],
    ['8 MB · 27 s', 'Chỉ giữ R 1000×1000 và W; cả luồng CIFAR-100 chạy trên CPU (E3)'],
    ['68,8%', 'Ảnh đổi miền, nhãn giữ nguyên: không quên lại có lợi, bản có quên chỉ 65,5% (E12)'],
  ];
  const tw = (COLW - 0.7 - 0.4) / 3;
  strengths.forEach(([num, cap], i) => {
    const tx = sx + 0.35 + i * (tw + 0.2);
    text(num, { x: tx, y: ra + 0.95, w: tw, h: 0.65, fontFace: HEAD, fontSize: 27, bold: true, color: ACCENT,
      valign: 'middle' });
    text(cap, { x: tx, y: ra + 1.65, w: tw, h: 1.5, fontSize: 15 });
  });

  // ---------- Row B: two weakness columns ----------
  const rb = ra + rah + 0.3, rbh = 12.55;
  const weakness = (x, n, cfg) => {
    const ix = x + 0.35, iw = COLW - 0.7;
    card(x, rb, COLW, rbh, TINT_WEAK, `Weakness ${n} card`);
    badge(ix, rb + 0.3, String(n), COL.foal);
    text(`Điểm yếu ${n}`, { x: ix + 0.78, y: rb + 0.3, w: iw - 0.78, h: 0.6, valign: 'middle', fontSize: 20, bold: true,
      color: WEAK });
    text(cfg.claim, { x: ix, y: rb + 1.05, w: iw, h: 1.15, fontFace: HEAD, fontSize: 28, bold: true });
    text([{ text: 'Paper ngầm cho rằng: ', options: { bold: true } }, { text: cfg.assume }],
      { x: ix, y: rb + 2.3, w: iw, h: 0.8, fontSize: 17 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ix, y: rb + 3.2, w: iw, h: 5.5, fill: { color: 'FFFFFF' },
      line: { color: 'FFFFFF' }, rectRadius: 0.08 });
    cfg.chart(ix + 0.1, rb + 3.3, iw - 0.2, 5.3);
    text([{ text: 'Vì sao: ', options: { bold: true } }, { text: cfg.why }],
      { x: ix, y: rb + 8.9, w: iw, h: 1.55, fontSize: 17 });
    text([{ text: 'Cách thử: ', options: { bold: true } }, { text: cfg.how }],
      { x: ix, y: rb + 10.45, w: iw, h: 0.65, fontSize: 14, color: MUTED });
    card(ix, rb + 11.1, iw, 1.2, 'FFFFFF', `Direction ${n}`);
    text([{ text: `→ Hướng phát triển ${n}: `, options: { bold: true, color: WEAK } }, { text: cfg.fix }],
      { x: ix + 0.2, y: rb + 11.1, w: iw - 0.4, h: 1.2, fontSize: 16, valign: 'middle' });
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
    why: 'RLS cho đúng ridge trên toàn bộ dữ liệu (điểm mạnh S1), nên trần của nó là một bộ phân loại tuyến tính trên feature đóng băng. RanPAC [2] cao hơn F-OAL ở cả 3 dataset (Aircraft +2,0, cả 3 seed); backbone yếu hơn (in1k) làm mất 6,7–14,2.',
    how: 'E3 giữ feature, đổi 4 bộ phân loại (F-OAL, RanPAC [2], SLDA [3], NCM [4]); E4 giữ F-OAL, đổi 3 backbone. 3 dataset × 3 seed.',
    fix: 'đầu tư vào feature. DINOv2 [6] đưa Aircraft từ 64,2 lên 79,8; head kiểu RanPAC (chiếu ReLU M = 10.000) thêm +1,2 CIFAR, +2,0 Aircraft.',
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
    why: 'Ridge cộng sai số của mọi ảnh như nhau, nên lớp có N_c ảnh kéo W theo tỉ lệ N_c và lớp hiếm bị kéo về phía lớp đông. Ở ρ = 100, A_avg 90,6 → 72,4. NCM không học chung nên chỉ mất 12 điểm; RanPAC (cũng là ridge) tụt giống F-OAL.',
    how: 'E11 giữ luồng CIFAR-100 gốc, bớt ảnh mỗi lớp theo hàm mũ đến khi lớp đông gấp ρ lần lớp hiếm; test vẫn cân bằng. Trục ρ không theo tỉ lệ.',
    fix: 'đánh trọng số π_c = N/(K·N_c) như AIR [5], vẫn dạng đóng, không lưu ảnh: ρ = 100 A_avg 72,4 → 86,9. Aircraft chỉ lên 26,1 → 34,6 vì 33/100 lớp còn đúng 1 ảnh.',
  });

  // ---------- Row C: other limits ----------
  const rc = rb + rbh + 0.3, rch = 1.95;
  card(M, rc, CW, rch, TINT_NEUTRAL, 'Other limits card');
  text('Giới hạn khác đã kiểm (chi tiết trong README)', { x: M + 0.35, y: rc + 0.18, w: CW - 0.7, h: 0.5,
    fontFace: HEAD, fontSize: 22, bold: true });
  const others = [
    ['γ, D chọn trên test.', 'Chọn trên test cao hơn chọn trên validation 4,5 điểm (Aircraft), 2,4 (DTD), lớn hơn độ lệch giữa các seed. GCV chọn γ không nhìn test, ngang mặc định.'],
    ['float32.', 'Cấu hình paper (γ = 1, float64) không sao. Hạ xuống float32 với γ nhỏ thì R mất xác định dương: CIFAR γ = 0,001 còn 8,1% (float64: 90,5%). Đối xứng hoá R là đủ cứu.'],
    ['Nhãn đổi giữa luồng.', 'F-OAL không bỏ được nhãn cũ: 56,3%; RLS có hệ số quên λ = 0,99 đạt 70,0% (DTD, 20/40 lớp đổi nhãn).'],
  ];
  const ow = (CW - 0.7 - 0.6) / 3;
  others.forEach(([b, t], i) => text([{ text: b + ' ', options: { bold: true } }, { text: t }],
    { x: M + 0.35 + i * (ow + 0.3), y: rc + 0.72, w: ow, h: 1.15, fontSize: 15 }));

  // ---------- Footer ----------
  text([
    { text: 'Cách đo: A_avg = độ chính xác trung bình sau mỗi task; mọi số là trung bình 3 seed (42, 123, 2026), ViT-B/16 augreg2_in21k_ft_in1k như paper; feature cache khớp số tái lập cũ 9/9 run (lệch ≤ 0,01 điểm). W&B (tag poster, nhóm poster_E1, E3, E4, E5, E10, E11, E12): forge.coreweave.com/wandb/caoban170106-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/hcmus-foal-reproduction', options: { breakLine: true } },
    { text: '[1] Zhuang et al., F-OAL, NeurIPS 2024 · [2] McDonnell et al., RanPAC, NeurIPS 2023 · [3] Hayes & Kanan, Deep SLDA, CVPRW 2020 · [4] Zhou et al., SimpleCIL, IJCV 2024 · [5] Fang et al., AIR, arXiv 2408.10349 · [6] Oquab et al., DINOv2, TMLR 2024' },
  ], { x: M, y: rc + rch + 0.2, w: CW, h: 0.9, fontSize: 12, color: MUTED, paraSpaceAfter: 4 });

  const out = process.argv[2] || 'poster_foal_nhom12.pptx';
  await pres.writeFile({ fileName: out });
  console.log('wrote', out, 'bottom of footer at', (rc + rch + 1.1).toFixed(2), 'of', H);
}
main();
