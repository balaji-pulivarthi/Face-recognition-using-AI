let videoStream = null;
let capturedFrames = [];
let debugMode = false;

function toggleDebugMode() {
    debugMode = document.getElementById('debugModeToggle').checked;
    const startCameraBtn = document.getElementById('startCameraBtn');
    const debugEnrollSection = document.getElementById('debugEnrollSection');
    
    if (debugMode) {
        startCameraBtn.classList.add('hidden');
        debugEnrollSection.classList.remove('hidden');
        // Stop camera if it was running
        if (videoStream) {
            videoStream.getTracks().forEach(track => track.stop());
            document.getElementById('cameraSection').style.display = 'none';
        }
    } else {
        startCameraBtn.classList.remove('hidden');
        debugEnrollSection.classList.add('hidden');
    }
}

function updateDebugFileNames() {
    const input = document.getElementById('debugImages');
    const display = document.getElementById('debugUploadArea');
    if (input.files && input.files.length > 0) {
        display.innerHTML = `
            <i data-lucide="file-check-2" width="32" height="32" style="color: var(--success)"></i>
            <p style="color: var(--text-main); font-weight: 500">${input.files.length} images selected</p>
            <span class="fake-btn" style="color: var(--text-muted)">Click to change images</span>
        `;
        lucide.createIcons();
    }
}

async function uploadDebugEnrollment() {
    const name = document.getElementById('name').value;
    const roll = document.getElementById('roll_number').value;
    const branch = document.getElementById('branch').value;
    const year = document.getElementById('academic_year').value;
    const fileInput = document.getElementById('debugImages');
    const btn = document.getElementById('debugEnrollBtn');
    
    if (!name || !roll || !branch || !year) {
        showAlert('enrollResult', "Please fill all student details first.", 'error');
        return;
    }
    
    if (!fileInput.files.length) {
        showAlert('enrollResult', "Please select at least one image.", 'error');
        return;
    }
    
    setBtnLoading(btn, true);
    const skeletonContainer = document.getElementById('enrollStateContainer');
    hideAlert('enrollResult');
    skeletonContainer.classList.remove('hidden');
    
    try {
        const formData = new FormData();
        formData.append('name', name);
        formData.append('roll_number', roll);
        formData.append('branch', branch);
        formData.append('academic_year', year);
        
        for (let i = 0; i < fileInput.files.length; i++) {
            formData.append('images', fileInput.files[i]);
        }
        
        const response = await fetch('/api/enroll', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        skeletonContainer.classList.add('hidden');
        
        if (data.status === 'success') {
            showAlert('enrollResult', data.message || "Enrollment complete.", 'success');
        } else {
            showAlert('enrollResult', data.message || "Error during enrollment.", 'error');
        }
    } catch (err) {
        console.error(err);
        skeletonContainer.classList.add('hidden');
        showAlert('enrollResult', "Failed to connect to server.", 'error');
    } finally {
        setBtnLoading(btn, false);
    }
}

// Helper to show/hide skeletons and buttons
function setBtnLoading(btnElement, isLoading) {
    if (isLoading) {
        btnElement.classList.add('loading');
        btnElement.disabled = true;
    } else {
        btnElement.classList.remove('loading');
        btnElement.disabled = false;
    }
}

function showAlert(elementId, message, type = 'info') {
    const el = document.getElementById(elementId);
    el.innerHTML = message;
    
    // Reset classes
    el.className = 'alert';
    if (type === 'success') {
        el.classList.add('alert-success');
        el.innerHTML = `<i data-lucide="check-circle-2" width="18" height="18"></i> ` + message;
    } else if (type === 'error') {
        el.classList.add('alert-error');
        el.innerHTML = `<i data-lucide="alert-circle" width="18" height="18"></i> ` + message;
    } else {
        el.classList.add('alert-info');
        el.innerHTML = `<i data-lucide="info" width="18" height="18"></i> ` + message;
    }
    
    el.classList.remove('hidden');
    
    // Re-init newly added icons
    if (typeof lucide !== 'undefined') lucide.createIcons();
}

function hideAlert(elementId) {
    const el = document.getElementById(elementId);
    el.classList.add('hidden');
    el.className = 'alert hidden';
}

async function startCamera() {
    const video = document.getElementById('webcam');
    const btn = document.querySelector('#enrollForm button.btn');
    
    setBtnLoading(btn, true);
    
    try {
        videoStream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = videoStream;
        document.getElementById('cameraSection').style.display = 'block';
    } catch (err) {
        showAlert('enrollResult', "Camera access denied or unavailable.", 'error');
        console.error(err);
    } finally {
        setBtnLoading(btn, false);
    }
}

async function captureFrames() {
    const video = document.getElementById('webcam');
    const instructionBox = document.getElementById('instructions');
    const btn = document.getElementById('captureBtn');
    
    setBtnLoading(btn, true);
    capturedFrames = [];
    
    const instructions = ["Look straight", "Look up", "Look down", "Look left", "Look right"];
    let currInstr = 0;
    
    instructionBox.innerText = instructions[0];
    
    // Create a temporary canvas to extract frames
    const canvas = document.createElement('canvas');
    canvas.width = 640; 
    canvas.height = 480;
    const ctx = canvas.getContext('2d');
    
    // Capture 20 frames over 20 seconds (1 frame per second)
    let framesCaptured = 0;
    const captureInterval = setInterval(() => {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        capturedFrames.push(canvas.toDataURL('image/jpeg'));
        
        framesCaptured++;
        
        // Change instruction every 4 frames (4 seconds)
        if (framesCaptured % 4 === 0 && currInstr < instructions.length - 1) {
            currInstr++;
            instructionBox.innerText = instructions[currInstr];
        }
        
        if (framesCaptured >= 20) {
            clearInterval(captureInterval);
            instructionBox.innerText = "Capture complete. Submitting...";
            submitEnrollment();
        }
    }, 1000);
}

async function submitEnrollment() {
    const name = document.getElementById('name').value;
    const roll = document.getElementById('roll_number').value;
    const branch = document.getElementById('branch').value;
    const year = document.getElementById('academic_year').value;
    
    const skeletonContainer = document.getElementById('enrollStateContainer');
    
    hideAlert('enrollResult');
    skeletonContainer.classList.remove('hidden');
    
    try {
        // Prepare FormData
        const formData = new FormData();
        formData.append('name', name);
        formData.append('roll_number', roll);
        formData.append('branch', branch);
        formData.append('academic_year', year);
        
        // Append all frames
        capturedFrames.forEach((frame, idx) => {
            formData.append(`frame_${idx}`, frame);
        });
        
        const response = await fetch('/api/enroll', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        skeletonContainer.classList.add('hidden');
        showAlert('enrollResult', data.message || "Enrollment complete.", 'success');
        
        // Stop camera
        if (videoStream) {
            videoStream.getTracks().forEach(track => track.stop());
            document.getElementById('cameraSection').style.display = 'none';
        }
        
    } catch (err) {
        console.error(err);
        skeletonContainer.classList.add('hidden');
        showAlert('enrollResult', "Error during enrollment.", 'error');
    } finally {
        const btn = document.getElementById('captureBtn');
        setBtnLoading(btn, false);
    }
}

async function uploadMedia() {
    const fileInput = document.getElementById('classMedia');
    const downloadBtn = document.getElementById('downloadBtn');
    const skeletonContainer = document.getElementById('dashboardStateContainer');
    const processBtn = document.getElementById('processBtn');
    
    if (!fileInput.files.length) {
        showAlert('uploadResult', "Please select a file to upload.", "error");
        return;
    }
    
    hideAlert('uploadResult');
    downloadBtn.classList.add('hidden');
    skeletonContainer.classList.remove('hidden');
    setBtnLoading(processBtn, true);
    
    const formData = new FormData();
    for (let i = 0; i < fileInput.files.length; i++) {
        formData.append('media', fileInput.files[i]);
    }
    formData.append('branch', document.getElementById('dash_branch').value);
    formData.append('academic_year', document.getElementById('dash_academic_year').value);
    
    try {
        const response = await fetch('/api/attendance', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        skeletonContainer.classList.add('hidden');
        
        if (data.status === 'success') {
            showAlert('uploadResult', "Processing Complete! Please verify attendance below.", "success");
            
            // Display annotated image
            const previewImg = document.getElementById('annotatedPreview');
            if (data.annotated_image) {
                previewImg.src = 'data:image/jpeg;base64,' + data.annotated_image;
                previewImg.style.display = 'block';
            } else {
                previewImg.style.display = 'none';
            }

            // Display overall accuracy
            const accuracyStats = document.getElementById('accuracyStats');
            const accuracyValue = document.getElementById('accuracyValue');
            if (data.overall_accuracy !== undefined) {
                accuracyValue.innerText = data.overall_accuracy + '%';
                accuracyStats.classList.remove('hidden');
            } else {
                accuracyStats.classList.add('hidden');
            }

            const listContainer = document.getElementById('verificationList');
            listContainer.innerHTML = '';
            
            data.results.forEach(student => {
                const isChecked = student.status === 'Present' ? 'checked' : '';
                const conf = student.confidence || 0;
                let confClass = 'conf-low';
                let confIcon = 'alert-triangle';
                
                if (conf >= 80) {
                    confClass = 'conf-high';
                    confIcon = 'shield-check';
                } else if (conf >= 50) {
                    confClass = 'conf-med';
                    confIcon = 'award';
                }

                const item = document.createElement('div');
                item.className = 'verification-item';
                item.innerHTML = `
                    <div class="verification-info">
                        <span class="verification-name">${student.name}</span>
                        <div class="verification-meta">
                            <span class="verification-roll">${student.roll_number}</span>
                            ${student.status === 'Present' ? `
                                <span class="confidence-badge ${confClass}">
                                    <i data-lucide="${confIcon}" width="12" height="12"></i>
                                    ${conf}% Match
                                </span>
                            ` : ''}
                        </div>
                    </div>
                    <label class="toggle-switch">
                        <input type="checkbox" class="attendance-toggle" data-id="${student.id}" data-roll="${student.roll_number}" data-name="${student.name}" ${isChecked}>
                        <span class="toggle-slider"></span>
                    </label>
                `;
                listContainer.appendChild(item);
            });
            
            lucide.createIcons();
            
            document.getElementById('verificationSection').classList.remove('hidden');
        } else {
            showAlert('uploadResult', "Error: " + data.message, "error");
        }
        
    } catch (err) {
        console.error(err);
        skeletonContainer.classList.add('hidden');
        showAlert('uploadResult', "Upload failed.", "error");
    } finally {
        setBtnLoading(processBtn, false);
    }
}

async function confirmAttendance() {
    const btn = document.getElementById('confirmBtn');
    const downloadBtn = document.getElementById('downloadBtn');
    const toggles = document.querySelectorAll('.attendance-toggle');
    
    setBtnLoading(btn, true);
    
    const attendanceList = [];
    toggles.forEach(t => {
        attendanceList.push({
            id: t.dataset.id,
            roll_number: t.dataset.roll,
            name: t.dataset.name,
            status: t.checked ? 'Present' : 'Absent'
        });
    });
    
    try {
        const response = await fetch('/api/attendance/confirm', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ attendance_list: attendanceList })
        });
        
        const data = await response.json();
        if (data.status === 'success') {
            showAlert('uploadResult', "Attendance officially marked!", "success");
            document.getElementById('verificationSection').classList.add('hidden');
            
            downloadBtn.href = `/api/reports/${data.job_id}`;
            downloadBtn.classList.remove('hidden');
        } else {
            showAlert('uploadResult', "Error confirming attendance: " + data.message, "error");
        }
    } catch (err) {
        console.error(err);
        showAlert('uploadResult', "Failed to confirm attendance.", "error");
    } finally {
        setBtnLoading(btn, false);
    }
}
