const imageInput = document.querySelector('#imageInput');
const startButton = document.querySelector('#startCamera');
const stopButton = document.querySelector('#stopCamera');
const confidence = document.querySelector('#confidence');
const statusText = document.querySelector('#status');
const resultImage = document.querySelector('#resultImage');
const placeholder = document.querySelector('#placeholder');
const detectionList = document.querySelector('#detectionList');
const count = document.querySelector('#count');
const video = document.querySelector('#video');
const canvas = document.querySelector('#canvas');
let stream = null;
let generation = 0;

confidence.addEventListener('input', () => document.querySelector('#confidenceValue').textContent = `${confidence.value}%`);

function stopCamera() {
  generation++;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  startButton.disabled = false;
  stopButton.disabled = true;
  statusText.textContent = 'Ready';
}

async function detect(blob, currentGeneration) {
  const data = new FormData();
  data.append('file', blob, 'frame.jpg');
  const response = await fetch(`/api/detect?confidence=${confidence.value / 100}`, {method: 'POST', body: data});
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || 'Detection failed');
  if (currentGeneration !== generation) return;
  resultImage.src = result.annotated_image;
  resultImage.hidden = false;
  placeholder.hidden = true;
  count.textContent = result.count;
  detectionList.replaceChildren();
  detectionList.className = result.count ? '' : 'empty';
  if (!result.count) detectionList.textContent = 'No objects detected at this confidence.';
  result.detections.forEach(item => {
    const row = document.createElement('div'); row.className = 'detection';
    const label = document.createElement('span'); label.textContent = item.label;
    const score = document.createElement('span'); score.textContent = `${Math.round(item.confidence * 100)}%`;
    row.append(label, score); detectionList.append(row);
  });
}

imageInput.addEventListener('change', async () => {
  stopCamera();
  const file = imageInput.files[0];
  if (!file) return;
  const current = generation;
  statusText.textContent = 'Processing';
  try { await detect(file, current); if (current === generation) statusText.textContent = 'Complete'; }
  catch (error) { if (current === generation) statusText.textContent = error.message; }
  imageInput.value = '';
});

startButton.addEventListener('click', async () => {
  stopCamera();
  const current = generation;
  startButton.disabled = true;
  statusText.textContent = 'Starting camera';
  try {
    const cameraStream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    if (current !== generation) { cameraStream.getTracks().forEach(track => track.stop()); return; }
    stream = cameraStream;
    video.srcObject = stream;
    await video.play();
    if (current !== generation) return;
    stopButton.disabled = false;
    statusText.textContent = 'Live';
    while (stream && current === generation) {
      const scale = Math.min(1, 960 / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale); canvas.height = Math.round(video.videoHeight * scale);
      canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.8));
      if (!frame) throw new Error('Could not capture a frame');
      await detect(frame, current);
    }
  } catch (error) {
    if (current === generation) { stopCamera(); statusText.textContent = error.message; }
  }
});
stopButton.addEventListener('click', stopCamera);
window.addEventListener('beforeunload', stopCamera);
