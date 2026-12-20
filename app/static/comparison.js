/* So sánh thực nghiệm và nhận diện cùng ảnh; giữ model chính độc lập. */
(() => {
  'use strict';
  let snapshot = null;
  const el = id => document.getElementById(id);
  const percent = value => value == null ? '—' : `${(value * 100).toFixed(2)}%`;
  const number = value => value == null ? '—' : value.toFixed(2);
  const node = (tag, text, className) => {
    const result = document.createElement(tag);
    if (text != null) result.textContent = text;
    if (className) result.className = className;
    return result;
  };

  function renderComparison() {
    if (!snapshot) return;
    const isTest = el('comparison-split').value === 'test';
    const body = el('comparison-body');
    const bars = el('comparison-bars');
    body.replaceChildren();
    bars.replaceChildren();
    for (const model of snapshot.models) {
      const metrics = isTest ? model.test?.overall : model.best_validation;
      const row = node('tr');
      row.append(node('td', model.name + (model.default ? ' · mặc định' : '') + (!model.available ? ' · thiếu trọng số' : '')));
      for (const key of ['precision', 'recall', 'map50', 'map50_95']) {
        row.append(node('td', percent(metrics?.[key])));
      }
      row.append(node('td', isTest ? number(model.test?.speed_ms_per_image?.inference) : '—'));
      row.append(node('td', number(model.weights_mb)));
      body.append(row);
      const barRow = node('div', null, 'comparison-bar-row');
      const track = node('div', null, 'comparison-bar-track');
      const fill = node('div', null, 'comparison-bar-fill');
      fill.style.width = `${Math.max(0, Math.min(1, metrics?.map50_95 || 0)) * 100}%`;
      track.append(fill);
      barRow.append(node('span', model.name), track, node('strong', percent(metrics?.map50_95)));
      bars.append(barRow);
    }
    if (isTest && snapshot.test_comparable) {
      const test = snapshot.models[0].test;
      el('comparison-status').textContent = `${test.images} ảnh Test · cùng lần benchmark · imgsz=${test.settings.imgsz} · batch=${test.settings.batch} · ${test.hardware.name} · PyTorch. Biểu đồ: mAP@0.5:0.95.`;
    } else if (isTest) {
      el('comparison-status').textContent = 'Chưa có đầy đủ kết quả Test cùng điều kiện cho các trọng số hiện tại. Số liệu cũ (nếu có) chỉ để tham khảo.';
    } else {
      el('comparison-status').textContent = 'Validation từ results.csv: lấy vòng có mAP@0.5:0.95 cao nhất của từng model. Đây là số liệu trong quá trình train; xem Test để đánh giá độc lập. Biểu đồ: mAP@0.5:0.95.';
    }
    el('comparison-download').classList.toggle('hidden', !snapshot.test_comparable);
  }

  async function refresh() {
    el('comparison-status').textContent = 'Đang tải số liệu…';
    el('comparison-refresh').disabled = true;
    try {
      const response = await fetch('/api/models');
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      snapshot = await response.json();
      const select = el('stats-model');
      const previous = select.value || snapshot.default_model;
      select.replaceChildren(...snapshot.models.map(model => {
        const option = node('option', model.name + (model.default ? ' · mặc định' : ''));
        option.value = model.id;
        return option;
      }));
      select.value = previous;
      renderComparison();
    } catch (error) {
      el('comparison-status').textContent = `Không thể tải số liệu: ${error.message}`;
    } finally {
      el('comparison-refresh').disabled = false;
    }
  }

  el('comparison-split').addEventListener('change', renderComparison);
  el('comparison-refresh').addEventListener('click', refresh);
  el('comparison-form').addEventListener('submit', async event => {
    event.preventDefault();
    const file = el('comparison-file').files[0];
    if (!file) return;
    if (file.size > 12 * 1024 * 1024) {
      el('comparison-image-status').textContent = 'Ảnh tối đa 12 MB.';
      return;
    }
    const button = el('comparison-submit');
    button.disabled = true;
    el('comparison-file').disabled = true;
    el('comparison-image-status').textContent = 'Đang chạy ba model. Lần đầu cần thêm thời gian nạp trọng số…';
    el('comparison-images').replaceChildren();
    try {
      const form = new FormData();
      form.append('file', file);
      const response = await fetch('/api/compare-image', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
      for (const result of data.results) {
        const card = node('article', null, 'comparison-image-card');
        card.append(node('h3', result.name));
        if (result.error) {
          card.append(node('p', result.error));
        } else {
          const image = node('img');
          image.src = `data:image/jpeg;base64,${result.image_b64}`;
          image.alt = `Kết quả ${result.name}`;
          card.append(image);
          card.append(node('p', `${result.count} phát hiện · ${number(result.speed_ms_per_image.inference)} ms suy luận`));
          const list = node('ul');
          for (const detection of result.detections) {
            list.append(node('li', `${detection.label} · ${percent(detection.confidence)}`));
          }
          if (!result.count) card.append(node('p', 'Không có phát hiện vượt ngưỡng.'));
          card.append(list);
        }
        el('comparison-images').append(card);
      }
      const settings = data.settings;
      el('comparison-image-status').textContent = `Hoàn tất · imgsz=${settings.imgsz} · confidence=${settings.conf} · IoU=${settings.iou} · ${settings.device}. Điểm tin cậy từng box không phải độ chính xác của model.`;
    } catch (error) {
      el('comparison-image-status').textContent = `Không thể so sánh: ${error.message}`;
    } finally {
      button.disabled = false;
      el('comparison-file').disabled = false;
    }
  });
  refresh();
})();
