// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const previewSection = document.getElementById('previewSection');
const uploadSection = document.querySelector('.upload-section .upload-area');
const previewImage = document.getElementById('previewImage');
const analyzeBtn = document.getElementById('analyzeBtn');
const resetBtn = document.getElementById('resetBtn');
const loading = document.getElementById('loading');
const resultsSection = document.getElementById('resultsSection');

// Result elements
const skinToneBadge = document.getElementById('skinToneBadge');
const skinToneName = document.getElementById('skinToneName');
const confidenceFill = document.getElementById('confidenceFill');
const confidenceText = document.getElementById('confidenceText');
const description = document.getElementById('description');
const characteristics = document.getElementById('characteristics');
const suggestions = document.getElementById('suggestions');
const visualizationImage = document.getElementById('visualizationImage');

// Color mapping for skin tones
const toneColors = {
    'Fair/Light': '#F5E6D3',
    'Medium': '#E0B894',
    'Tan/Olive': '#C49A6C',
    'Brown': '#8B5A2B',
    'Dark/Deep': '#4A2C1A'
};

// Event Listeners
uploadArea.addEventListener('click', () => {
    imageInput.click();
});

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#667eea';
    uploadArea.style.background = '#f0f4ff';
});

uploadArea.addEventListener('dragleave', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#cbd5e0';
    uploadArea.style.background = '#f8fafc';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#cbd5e0';
    uploadArea.style.background = '#f8fafc';
    
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleImageUpload(file);
    }
});

imageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleImageUpload(file);
    }
});

resetBtn.addEventListener('click', resetUpload);

analyzeBtn.addEventListener('click', analyzeImage);

// Functions
function handleImageUpload(file) {
    // Validate file size (16MB max)
    if (file.size > 16 * 1024 * 1024) {
        alert('File size too large. Please upload an image less than 16MB.');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadSection.style.display = 'none';
        previewSection.style.display = 'block';
    };
    reader.readAsDataURL(file);
}

function resetUpload() {
    imageInput.value = '';
    uploadSection.style.display = 'block';
    previewSection.style.display = 'none';
    resultsSection.style.display = 'none';
    loading.style.display = 'none';
}

async function analyzeImage() {
    const file = imageInput.files[0];
    if (!file) return;
    
    // Show loading
    previewSection.style.display = 'none';
    loading.style.display = 'block';
    resultsSection.style.display = 'none';
    
    // Create form data
    const formData = new FormData();
    formData.append('image', file);
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.status === 'error') {
            alert(data.error);
            resetUpload();
            return;
        }
        
        // Display results
        displayResults(data);
        
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred while analyzing the image. Please try again.');
        resetUpload();
    }
}

function displayResults(data) {
    // Hide loading
    loading.style.display = 'none';
    
    // Set skin tone badge color
    skinToneBadge.style.background = toneColors[data.skin_tone] || '#667eea';
    
    // Set text values
    skinToneName.textContent = data.skin_tone;
    confidenceFill.style.width = `${data.confidence}%`;
    confidenceText.textContent = `Confidence: ${data.confidence}%`;
    description.textContent = data.description;
    characteristics.textContent = data.characteristics;
    suggestions.textContent = data.suggestions;
    
    // Set visualization image
    visualizationImage.src = data.visualization;
    
    // Show results
    resultsSection.style.display = 'block';
    
    // Smooth scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// Add some animation on page load
document.addEventListener('DOMContentLoaded', () => {
    const header = document.querySelector('header');
    header.style.opacity = '0';
    header.style.transform = 'translateY(-20px)';
    
    setTimeout(() => {
        header.style.transition = 'all 0.5s ease';
        header.style.opacity = '1';
        header.style.transform = 'translateY(0)';
    }, 100);
});