class DeepShieldAPI {

    async detectImage(file) {

        const formData = new FormData();

        formData.append("file", file);

        const response = await fetch(

            `${BACKEND_URL}/detect-image`,

            {
                method: "POST",
                body: formData
            }

        );

        if (!response.ok) {

            throw new Error(
                "Image Detection Failed"
            );

        }

        return await response.json();

    }

    async detectVideo(file) {

        const formData = new FormData();

        formData.append("file", file);

        const response = await fetch(

            `${BACKEND_URL}/detect-video`,

            {
                method: "POST",
                body: formData
            }

        );

        if (!response.ok) {

            throw new Error(
                "Video Detection Failed"
            );

        }

        return await response.json();

    }

}

const api = new DeepShieldAPI();