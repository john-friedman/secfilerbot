const overlay = document.getElementById('drag-overlay');
const chipsContainer = document.getElementById('file-chips');

// Exposed so other scripts (e.g. the chatbot) can read attached files
const attachedFiles = [];

document.addEventListener('dragover', e => {
  e.preventDefault();
  showOverlay();
});

document.addEventListener('dragleave', e => {
  if (e.relatedTarget === null) hideOverlay();
});

document.addEventListener('drop', e => {
  e.preventDefault();
  hideOverlay();
  const files = Array.from(e.dataTransfer.files);
  if (files.length) addFiles(files);
});

function showOverlay() {
  overlay.classList.add('active');
}

function hideOverlay() {
  overlay.classList.remove('active');
}

function addFiles(files) {
  const added = [];
  files.forEach(file => {
    if (attachedFiles.find(f => f.name === file.name)) return; // no duplicates
    attachedFiles.push(file);
    renderChip(file);
    added.push(file.name);
  });
  if (added.length) {
    document.dispatchEvent(new CustomEvent('secfilerbot:files-added', {detail: {files: added}}));
  }
}

function renderChip(file) {
  const chip = document.createElement('div');
  chip.className = 'file-chip';
  chip.dataset.name = file.name;

  const icon = document.createElement('span');
  icon.className = 'file-chip-icon';
  icon.textContent = 'file';

  const name = document.createElement('span');
  name.className = 'file-chip-name';
  name.textContent = file.name;
  name.title = file.name;

  const remove = document.createElement('span');
  remove.className = 'file-chip-remove';
  remove.textContent = 'x';
  remove.title = 'Remove';
  remove.addEventListener('click', () => {
    const idx = attachedFiles.findIndex(f => f.name === file.name);
    if (idx !== -1) attachedFiles.splice(idx, 1);
    chip.remove();
  });

  chip.appendChild(icon);
  chip.appendChild(name);
  chip.appendChild(remove);
  chipsContainer.appendChild(chip);
}

function clearFiles() {
  attachedFiles.splice(0, attachedFiles.length);
  chipsContainer.textContent = '';
}
