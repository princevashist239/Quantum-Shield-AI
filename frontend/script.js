/* =========================================================================
           DRAG & DROP WITH LIVE MEDIA PREVIEWS
           ========================================================================= */
        function setupDragAndDrop(zoneSelector, inputId, type) {
            const dropZone = document.querySelector(zoneSelector);
            const fileInput = document.getElementById(inputId);
            const originalHTML = dropZone.innerHTML; // Cache original UI

            // Prevent default browser behavior (opening the file in a new tab)
            ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
                dropZone.addEventListener(eventName, e => {
                    e.preventDefault();
                    e.stopPropagation();
                }, false);
            });

            // Add visual glow when dragging over
            ['dragenter', 'dragover'].forEach(eventName => {
                dropZone.addEventListener(eventName, () => dropZone.classList.add('drag-active'), false);
            });

            // Remove glow when leaving
            ['dragleave', 'drop'].forEach(eventName => {
                dropZone.addEventListener(eventName, () => dropZone.classList.remove('drag-active'), false);
            });

            // Handle dropped files
            dropZone.addEventListener('drop', e => {
                let dt = e.dataTransfer;
                let files = dt.files;
                handleFiles(files);
            }, false);

            // Handle click uploads
            fileInput.addEventListener('change', function() {
                handleFiles(this.files);
            });

            function handleFiles(files) {
                if (files.length === 0) return;
                const file = files[0];

                // IMAGE PREVIEW LOGIC
                if (type === 'image' && file.type.startsWith('image/')) {
                    const reader = new FileReader();
                    reader.readAsDataURL(file);
                    reader.onloadend = function() {
                        dropZone.innerHTML = `
                            <img src="${reader.result}" style="max-height: 220px; border-radius: 12px; box-shadow: 0 15px 35px rgba(0,0,0,0.6); object-fit: cover;">
                            <p style="margin-top: 20px; color: var(--neon-green); font-weight: 600; font-size: 1.1rem;">
                                <i data-lucide="check-circle" style="width: 18px; height: 18px; display: inline-block; vertical-align: middle;"></i> 
                                Asset Loaded: ${file.name}
                            </p>`;
                        lucide.createIcons(); // Refresh injected icons
                    }
                } 
                // VIDEO PREVIEW LOGIC
                else if (type === 'video' && file.type.startsWith('video/')) {
                    const videoUrl = URL.createObjectURL(file);
                    dropZone.innerHTML = `
                        <video src="${videoUrl}" controls style="max-height: 220px; border-radius: 12px; box-shadow: 0 15px 35px rgba(0,0,0,0.6);"></video>
                        <p style="margin-top: 20px; color: var(--neon-green); font-weight: 600; font-size: 1.1rem;">
                            <i data-lucide="check-circle" style="width: 18px; height: 18px; display: inline-block; vertical-align: middle;"></i> 
                            Video Loaded: ${file.name}
                        </p>`;
                    lucide.createIcons();
                }
            }
        }

        // Initialize for Image and Video Zones
        setupDragAndDrop('#view-image .upload-zone', 'imageLoader', 'image');
        setupDragAndDrop('#view-video .upload-zone', 'videoLoader', 'video');