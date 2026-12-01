/**
 * AgroVision AI - Image Upload Module
 * Handles drag & drop, file selection, validation, metadata extraction, and previews
 */

const UploadManager = (() => {
    let currentImageState = {
        file: null,
        src: null,
        width: 0,
        height: 0,
        name: '',
        size: 0,
        isPreset: false
    };

    // DOM Elements
    let dropzone, fileInput, browseBtn, previewContainer, previewImg, filenameEl, sizeEl, dimEl, removeBtn, detectBtn;

    function init() {
        dropzone = document.getElementById('dropzone');
        fileInput = document.getElementById('fileInput');
        browseBtn = document.getElementById('browseBtn');
        previewContainer = document.getElementById('previewContainer');
        previewImg = document.getElementById('previewImg');
        filenameEl = document.getElementById('previewFilename');
        sizeEl = document.getElementById('previewSize');
        dimEl = document.getElementById('previewDimensions');
        removeBtn = document.getElementById('removeImageBtn');
        detectBtn = document.getElementById('startDetectionBtn');

        if (!dropzone) return;

        setupDragAndDrop();
        setupFileInput();
        setupSamplePresets();
    }

    function setupDragAndDrop() {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, preventDefaults, false);
            document.body.addEventListener(eventName, preventDefaults, false);
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, () => dropzone.classList.add('dragover'), false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, () => dropzone.classList.remove('dragover'), false);
        });

        dropzone.addEventListener('drop', handleDrop, false);
        dropzone.addEventListener('click', (e) => {
            if (e.target !== browseBtn && !browseBtn.contains(e.target)) {
                fileInput.click();
            }
        });

        if (browseBtn) {
            browseBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                fileInput.click();
            });
        }

        if (removeBtn) {
            removeBtn.addEventListener('click', clearImage);
        }
    }

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files.length > 0) {
            handleFileSelect(files[0]);
        }
    }

    function setupFileInput() {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleFileSelect(e.target.files[0]);
            }
        });
    }

    function setupSamplePresets() {
        const sampleBtns = document.querySelectorAll('.sample-preset-btn');
        sampleBtns.forEach(btn => {
            btn.addEventListener('click', (e) => {
                const sampleSrc = e.currentTarget.dataset.sampleSrc;
                const sampleName = e.currentTarget.dataset.sampleName || 'Cornfield_Sample.jpg';
                loadPresetImage(sampleSrc, sampleName);
            });
        });
    }

    function validateFile(file) {
        const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
        const maxSize = 20 * 1024 * 1024; // 20MB

        const extension = (file.name.split('.').pop() || '').toLowerCase();
        if (!validTypes.includes(file.type) && !['jpg', 'jpeg', 'png'].includes(extension)) {
            App.showToast('Invalid File Type', 'Please upload a valid JPG, JPEG, or PNG image.', 'error');
            return false;
        }

        if (file.size > maxSize) {
            App.showToast('File Too Large', 'Maximum file size allowed is 20MB.', 'error');
            return false;
        }

        return true;
    }

    function handleFileSelect(file) {
        if (!validateFile(file)) return;

        const reader = new FileReader();
        reader.onerror = () => App.showToast('Read Failed', 'The selected image could not be read. Please try another file.', 'error');
        reader.onload = (e) => {
            const src = e.target.result;
            const img = new Image();
            img.onerror = () => App.showToast('Invalid Image', 'This file could not be opened as an image.', 'error');
            img.onload = () => {
                currentImageState = {
                    file: file,
                    src: src,
                    width: img.naturalWidth,
                    height: img.naturalHeight,
                    name: file.name,
                    size: file.size,
                    isPreset: false
                };
                renderPreview();
                App.showToast('Image Loaded', `Successfully selected ${file.name}`, 'info');
            };
            img.src = src;
        };
        reader.readAsDataURL(file);
    }

    async function loadPresetImage(src, name) {
        try {
            const resp = await fetch(src);
            if (!resp.ok) throw new Error('HTTP ' + resp.status);
            const blob = await resp.blob();
            const file = new File([blob], name || 'sample.png', { type: blob.type || 'image/png' });
            const dataUrl = await new Promise((res, rej) => {
                const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(file);
            });
            const img = new Image();
            img.onload = () => {
                currentImageState = { file, src: dataUrl, width: img.naturalWidth, height: img.naturalHeight,
                                      name: file.name, size: file.size, isPreset: true };
                renderPreview();
                App.showToast('Sample Loaded', `Loaded sample image: ${file.name}`, 'info');
            };
            img.onerror = () => App.showToast('Sample Unavailable', 'The sample image could not be opened.', 'error');
            img.src = dataUrl;
        } catch (e) {
            App.showToast('Sample Unavailable', 'The sample image could not be loaded.', 'error');
        }
    }

    function formatFileSize(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    function renderPreview() {
        if (!currentImageState.src) return;

        previewImg.src = currentImageState.src;
        filenameEl.textContent = currentImageState.name;
        sizeEl.textContent = formatFileSize(currentImageState.size);
        dimEl.textContent = `${currentImageState.width} × ${currentImageState.height} px`;

        dropzone.style.display = 'none';
        previewContainer.classList.add('active');
        if (detectBtn) detectBtn.disabled = false;
    }

    function clearImage() {
        currentImageState = { file: null, src: null, width: 0, height: 0, name: '', size: 0, isPreset: false };
        if (fileInput) fileInput.value = '';
        dropzone.style.display = 'block';
        previewContainer.classList.remove('active');
        if (document.getElementById('resultsContainer')) document.getElementById('resultsContainer').classList.remove('active');
        if (document.getElementById('uploadContainer')) document.getElementById('uploadContainer').style.display = 'block';
        if (detectBtn) detectBtn.disabled = true;
    }

    return {
        init,
        getImageState: () => currentImageState,
        clearImage,
        loadPresetImage
    };
})();
